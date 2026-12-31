"""Run the same requests as C32 in a single 128-slot wave with streaming checks."""

import argparse
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import dash_run as dash
import evidence as ev
import gpuwerk32_run as replay
import logit_stream
import packed_queue_check as queue
import queue128_check as check
import record as r
import retrieval_check
import search_check
import state_roll_run as state
import study


def capture_qsa(stack, runner, grouped, interleaved=False, striped=None, quad=False):
    """Observe the actual launch and device position view during capture."""
    cls = runner.attention.independent.Group
    membership = runner.attention.membership
    kernels = membership._loaded(runner.device)
    handle = kernels["group_value"]
    states = {
        int(kernels[name]): name
        for name in ("batch_delta16_e8", "batch_delta4_e8")
        if name in kernels
    }
    state_blocks = []
    launch = membership._launch
    step = cls.append
    lookup = {id(runner.text.layers[i].self_attn): i for i in range(3, 40, 4)}
    slots = []
    grid = []

    def observe(panel, op, query, kv, index, angles, positions):
        if torch.cuda.is_current_stream_capturing():
            slots.append((lookup[id(op)], positions.data_ptr(), panel.width))
        return step(panel, op, query, kv, index, angles, positions)

    def record(fn, blocks, threads, *ts, rows=1, planes=1, control=None):
        if (
            striped is not None
            and int(fn) in states
            and torch.cuda.is_current_stream_capturing()
        ):
            state_blocks.append(
                [states[int(fn)], blocks, rows, planes, threads, len(ts)]
            )
        if int(fn) == int(handle) and torch.cuda.is_current_stream_capturing():
            grid.append(["group_value", blocks, rows, planes, threads, len(ts)])
        return launch(
            fn, blocks, threads, *ts, rows=rows, planes=planes, control=control
        )

    stack.enter_context(patch.object(membership, "_launch", record))
    stack.enter_context(patch.object(cls, "append", observe))
    worker = runner.w3_batch128(
        fused=True,
        grouped=grouped,
        interleaved=interleaved,
        **({"striped": striped} if striped is not None else {}),
        **({"quad": True} if quad else {}),
    )
    addresses = {worker.positions[j:].data_ptr(): j for j in range(128)}
    return worker, {
        "value_grid": grid,
        **({"state_blocks": state_blocks} if striped is not None else {}),
        "qsa_slots": [[i, addresses[p], n] for i, p, n in slots],
    }


def capture(api, runner, profile):
    start = r.clock()
    launch = api.front._launch
    functions = import_module(api.__name__ + ".parity")._functions(runner.device)
    keys = {
        id(v): k for k, v in functions.items() if k.startswith("w3_") and "_tiles_" in k
    }
    grid = []
    gather = []
    head = []
    context, handles, run = runner.front
    grouped = profile.get("rust_vocab32", False)
    grouped_grids = []
    panels = []
    panel_handles = (
        {id(v): k for k, v in handles.items() if k.startswith("panel_i8_")}
        if "interleaved" in profile
        else {}
    )
    grouped_handles = (
        {
            id(handles[k]): k
            for k in (
                "residual_decode",
                "ple_independent_ids",
                "ple_independent_filter",
            )
        }
        if profile.get("wave")
        else {}
    )
    extra = (
        {
            id(handles[k]): k
            for k in ("gather_tiles", "gather_tile_vectors", "vocab4_d32")
        }
        if grouped
        else {}
    )

    def routes(fn, blocks, threads, *tensors, rows=1, control=None):
        if id(fn) in panel_handles and torch.cuda.is_current_stream_capturing():
            panels.append([panel_handles[id(fn)], blocks, rows, threads, len(tensors)])
        if id(fn) in grouped_handles and torch.cuda.is_current_stream_capturing():
            grouped_grids.append(
                [grouped_handles[id(fn)], blocks, rows, threads, len(tensors)]
            )
        if id(fn) in extra and torch.cuda.is_current_stream_capturing():
            name = extra[id(fn)]
            record = head if name == "vocab4_d32" else gather
            record.append([name, blocks, rows, threads, len(tensors)])
        return run(fn, blocks, threads, *tensors, rows=rows, control=control)

    def observe(fn, blocks, threads, *tensors, rows=1, control=None):
        if id(fn) in keys and torch.cuda.is_current_stream_capturing():
            grid.append([keys[id(fn)], blocks, rows, threads])
        return launch(fn, blocks, threads, *tensors, rows=rows, control=control)

    policy, paired = check.prior.kernels(profile)
    config = check.prior.tile.config
    with ExitStack() as stack:
        stack.enter_context(patch.object(api.front, "_launch", observe))
        if grouped:
            stack.enter_context(
                patch.object(runner, "front", (context, handles, routes))
            )
        names = stack.enter_context(api.front.observe(graph_only=True))
        observations = {}
        if "grouped" in profile:
            worker, observations = capture_qsa(
                stack,
                runner,
                profile["grouped"],
                profile.get("interleaved", False),
                profile.get("striped"),
                profile.get("quad", False),
            )
            if "interleaved" in profile:
                observations["panels"] = panels
        elif profile.get("wave") is not None:
            worker = runner.w3_batch128(fused=profile["wave"] == "fused")
        else:
            if grouped:
                stack.enter_context(api.front.w3_tile_vectors(profile["vector_tiles"]))
            stack.enter_context(
                api.front.w3_tile_shapes(config(policy["up"]), config(policy["down"]))
            )
            stack.enter_context(api.front.paired_panel(paired))
            if profile["state"] is not None:
                p, w = (
                    (8, 16)
                    if grouped
                    else check.prior.state.sweep.PARAMS[profile["state"]]
                )
                stack.enter_context(
                    runner.attention.rust_batch_state(period=p, warps=w)
                )
            worker = runner.batch(check.N, **check.PANELS, rust_vocab32=grouped)
    if profile.get("join"):
        import generate

        worker = generate.w3_prefill(worker, profile["join"])
        ev.check(
            worker._prompt_projections.cuts
            and not worker._prompt_projections.exact
            and worker.prefill_group == 16,
            "Expected the shared W3 prefill",
        )
    else:
        worker.set_prefill_group(queue.GROUP)
    plan = worker._state_plan
    row = {
        "setup_ns": r.clock() - start,
        "calls": [
            k
            for k in names
            if k == "compact_tiles"
            or "panel_i8_" in k
            or k.startswith(("mixer_", "w3_", "w2_", "p4_"))
        ],
        "state": None if plan is None else f"p{plan.period}w{plan.warps}",
        "delta_grid": {} if plan is None else dict(plan.calls),
        "extra_bytes": worker.pending_state_bytes,
        "expert_grid": grid,
    }
    if grouped:
        row.update(gather_grid=gather, vocab_grid=head)
    if profile.get("wave"):
        row["group_grid"] = grouped_grids
    row.update(observations)
    check.arm(row, profile)
    return worker, row


def exercise(api, runner, d, ids, gold):
    workers = {}
    for tag, profile in d["profiles"].items():
        workers[tag], d["arms"][tag] = capture(api, runner, profile)
        print("captured", tag, profile, torch.cuda.max_memory_allocated(), flush=True)
    for tag, worker in workers.items():
        with api.front.observe() as events:
            results, steps = logit_stream.proof(worker, ids, d["limit"])
        state.clean(worker)
        row = {
            "results": results,
            "schedule": steps,
            "heads": events.count("shared_prompt_head"),
            "plans": events.count("prompt_plan"),
            "stored_logits": 0,
        }
        profile = d["profiles"][tag]
        if "join" in profile:
            import prefill_join_check

            row["prompts"] = {k: events.count(k) for k in prefill_join_check.CALLS}
        check.proof(row, gold, profile)
        d["arms"][tag]["proof"] = row
        print(
            "streamed", tag, len(results), torch.cuda.max_memory_allocated(), flush=True
        )
    for tag in check.ab.ORDER:
        run = state.timed(workers[tag], ids)
        check.ab.local.times(run, gold)
        d["runs"].append({"layout": tag, "waves": [run]})
        print("timed", tag, run["ns"], flush=True)


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / "result.json"
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Choose a new directory")
    source = check.inputs(a)
    refs, long, control, profiles, gold = source
    path = a.private / (check.wide.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == refs[3], "Wrong W3 cache")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    work, meta = replay.render(tok, a.suite, cuda=True)
    study.equal(meta, long["inputs"], "Different inputs")
    prompts = [x.input_ids for x in work]
    d = r.named_environment(
        {n: retrieval_check.source(n) for n in sorted(check.sources(profiles))}
    )
    settings = check.ab.local.settings(check.wide.PROFILE)
    d.update(
        profiles=profiles,
        settings=settings,
        width=check.N,
        group=check.prompt_group(profiles),
        panels=check.PANELS,
        limit=512,
        status=[long["verified"], control["verified"]],
        cache=refs[3],
        arms={},
        runs=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    api, _, att, rms = dash.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    with api.decoder(model, att, rms=rms, **settings) as runner:
        ev.check(
            runner.predictor is None and runner.head is None, "Unexpected sampling path"
        )
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, refs[1]["traces"], "Serial replay changed")
        d["traces"] = ev.fingerprint(stamp)
        exercise(api, runner, d, prompts, gold)
        d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(check.audit(d, source, True), flush=True)
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)
    check.variants(p)
    p.set_defaults(git=True)
    run(p.parse_args())
