"""Measure two independent changes to a 32-slot CUDA Rust graph on identical prompts."""

import argparse
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import accuracy
import dash_run as dash
import evidence as ev
import generate
import gpuwerk32_run as replay
import packed_queue_check as queue
import record as r
import retrieval_check
import search_check
import study
import tile_roll_run as tile
import torch
import vocab32_check as check
from transformers import AutoTokenizer


def projection(api, runner, *, previous=None):
    pairs = import_module(api.__name__ + ".pairs")
    head = runner.model.lm_head
    generator = torch.Generator(device="cuda").manual_seed(741)
    x = torch.randn(
        32, 1, 2048, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    x[2:4].zero_()
    x[3].neg_()
    parts = x.split(8)

    def apply(wide):
        if wide or previous is not None:
            return pairs.vocabulary(runner.front if wide else previous, head, parts)
        return torch.cat(
            [
                v
                for span in (parts[:2], parts[2:])
                for v in pairs.forward(runner.front, head, span)
            ]
        )

    graphs, outputs = [], []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for wide in (False, True):
            apply(wide)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                scores = apply(wide)
            outputs.append(scores)
            graphs.append(graph)
            for _ in range(5):
                graph.replay()
        a, b = outputs
        ev.check(
            torch.isfinite(a).all()
            and torch.equal(a.view(torch.int16), b.view(torch.int16)),
            "Changed scores",
        )
        times = []
        for label in check.MICRO:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(check.REPLAY):
                graphs[label].replay()
            end.record()
            end.synchronize()
            times.append([label, round(begin.elapsed_time(end) * 1e6)])
        result = {
            "input": accuracy.checksum(x),
            "old": accuracy.checksum(a),
            "new": accuracy.checksum(b),
            "elements": a.numel(),
            "replays": check.REPLAY,
            "events": times,
        }
    torch.cuda.current_stream().wait_stream(stream)
    if previous is not None:
        # Independent unpack and one full-size GEMV per row. Using a
        # truncated output matrix can select a different accumulation tree.
        mat = head.packed.reference().reshape(ev.V, 2048)
        ref = torch.cat([torch.nn.functional.linear(row, mat) for row in x.split(1)])
        ev.check(
            torch.equal(ref.view(torch.int16), a.view(torch.int16)),
            "Full vocabulary reference mismatch",
        )
        result["linear"] = accuracy.checksum(ref)
    labels = ("d16_ms", "d32_ms") if previous is None else ("leader_ms", "exchange_ms")
    print("projection", check.projection(result, labels=labels), flush=True)
    return result


def capture(
    api,
    runner,
    profile,
    *,
    vector=False,
    tiles=False,
    record_routes=False,
    mixed=False,
    column=False,
    group_ple=False,
    row_norm=False,
    pack_exponents=False,
    group_qsa=False,
    rust_group_qsa=False,
):
    start = r.clock()
    policy, paired = check.preset.kernels(profile)
    if tiles:
        policy = dict.fromkeys(("up", "down"), "col4" if column else "v4")
    gather = []
    context, handles, run = runner.front
    keys = {id(handles[k]): k for k in check.HEADS}
    routes = (
        {id(handles[k]): k for k in ("gather_tiles_live", "gather_tile_vectors_live")}
        if record_routes
        else {}
    )
    grid = []

    def observe(fn, blocks, threads, *tensors, rows=1, control=None):
        if id(fn) in routes and torch.cuda.is_current_stream_capturing():
            gather.append([routes[id(fn)], blocks, rows, threads, len(tensors)])
        if id(fn) in keys and rows == 97 and torch.cuda.is_current_stream_capturing():
            grid.append([keys[id(fn)], blocks, rows, threads])
        return run(fn, blocks, threads, *tensors, rows=rows, control=control)

    def factory():
        return generate.prepare_queue32(
            runner,
            profile["panels"],
            profile["state"],
            rust_vocab32=profile["rust_vocab32"],
            vector_state=vector,
            **({"pack_state_exponents": True} if pack_exponents else {}),
            vector_tiles=tiles,
            column_fma=column,
            mixed_panel=mixed,
            **({"group_ple": True} if group_ple else {}),
            **({"row_norm": True} if row_norm else {}),
            **({"group_qsa": True} if group_qsa else {}),
            **({"rust_group_qsa": True} if rust_group_qsa else {}),
        )

    with patch.object(runner, "front", (context, handles, observe)):
        worker, names, experts, attention = tile.make(
            api, runner, policy, paired, factory=factory, mixed=mixed
        )
    plan = worker._state_plan
    actual = dict(
        profile, state=f"p{plan.period}w{plan.warps}", rust_vocab32=worker.rust_vocab32
    )
    row = {
        "setup_ns": r.clock() - start,
        "calls": names,
        "expert_grid": experts,
        "attention_grid": attention,
        "delta_grid": dict(plan.calls),
        "extra_bytes": worker.pending_state_bytes,
        "vocab_grid": grid,
        "profile": actual,
    }
    ev.check(plan.vector is vector, "Wrong state layout")
    if record_routes:
        row["gather_grid"] = gather
    check.arm(
        row,
        profile,
        vector=vector,
        tiles=tiles,
        mixed=mixed,
        column=column,
        pack_exponents=pack_exponents,
    )
    return worker, row


def clean(worker):
    p = worker._state_plan
    ev.check(
        p.depth == 0 and p.mode == p.limit == p.command.item(), "Uncommitted state"
    )


def exercise(api, runner, d, prompts, gold):
    d["projection"] = projection(api, runner)
    workers = {}
    for tag in check.ORDER:
        workers[tag], d["arms"][tag] = capture(api, runner, check.settings(tag))
        print("captured", tag, d["arms"][tag]["vocab_grid"], flush=True)
    for tag, worker in workers.items():
        with api.front.observe() as calls:
            traces, schedule = replay.proof(worker, prompts, d["limit"])
        clean(worker)
        proof = {
            "results": traces,
            "schedule": schedule,
            "heads": calls.count("shared_prompt_head"),
            "plans": calls.count("prompt_plan"),
        }
        check.proof(gold, proof)
        d["arms"][tag]["proof"] = proof
        print("proof", tag, sum(x["tokens"] for x in gold), flush=True)
    for tag in check.TRIALS:
        worker = workers[tag]
        run = replay.timed(worker, prompts, d["limit"], sync=True)
        clean(worker)
        check.timing(gold, run)
        d["runs"].append(dict(run, layout=tag))
        print("timed", tag, run["ns"], flush=True)


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / "result.json"
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Choose a new directory")
    source = check.inputs(a)
    refs, long = source
    path = a.private / (check.wide.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == refs[3], "Wrong W3 cache")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    work, meta = replay.render(tok, a.suite, cuda=True)
    study.equal(meta, long["inputs"], "Different inputs")
    prompts = [x.input_ids for x in work[: check.N]]
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    settings = check.preset.ab.local.settings(check.wide.PROFILE)
    d.update(
        settings=settings,
        width=32,
        group=queue.GROUP,
        panels=queue.PANELS,
        limit=512,
        status=long["verified"],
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
        exercise(api, runner, d, prompts, long["runs"][0]["serial"][: check.N])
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
    p.set_defaults(git=True)
    run(p.parse_args())
