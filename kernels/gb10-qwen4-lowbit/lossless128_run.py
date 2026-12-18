"""Retain every native BF16 answer, raw logit, score and cache across 128 requests."""

import argparse
import hashlib
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

import accelerated
import accuracy
import dash_run as dash
import evidence as ev
import lossless128_check as check
import many_run as trial
import record as r
import retrieval_check
import search_check
import study


def before(api, d):
    from cuda.bindings import driver as cu

    import predicated_check as source

    def ok(value):
        status, item = value
        ev.check(status == cu.CUresult.CUDA_SUCCESS, "Cannot load previous head")
        return item

    current = Path(api.front.__file__).with_name("device.ptx")
    digest = hashlib.sha256(current.read_bytes()).hexdigest()
    ev.check(digest == check.AFTER, "Different current lossless kernel")
    d["ptx"] = [check.BEFORE, digest]
    d["previous"] = check.PREVIOUS
    raw = source.ptx(check.PREVIOUS, check.BEFORE)
    mod = ok(cu.cuModuleLoadData(raw + b"\0"))
    return mod, ok(cu.cuModuleGetFunction(mod, b"vocab12_d32"))


def effective(tag, fn, blocks, threads, old, *, current=check.AFTER):
    # All three kernels cover four output rows per warp. Only the first
    # baseline uses the old launch of 8 warps per block.
    ev.check((blocks, threads) == (320, 64), "Expected full-vocabulary projection")
    if tag.startswith("old"):
        ev.check(old is not None and int(fn) != int(old), "Missing previous handle")
        if tag == "old8":
            blocks, threads = 80, 256
        return old, blocks, threads, check.BEFORE
    return fn, blocks, threads, current


def measure(api, runner, old):
    from importlib import import_module

    pairs = import_module(api.__name__ + ".pairs")
    weight = runner.model.lm_head.packed
    device = weight.low.device
    generator = torch.Generator(device=device).manual_seed(7319)
    x = torch.randn(64, 2048, device=device, dtype=torch.bfloat16, generator=generator)
    x[0].zero_()
    x[16].fill_(-0.0)
    x[31, ::4] *= 2**15
    raw = weight.reference().view(248320, 2048)
    ref = torch.cat([torch.nn.functional.linear(t, raw) for t in x.split(1)])
    fixture = {
        "raw": accuracy.checksum(raw),
        "input": accuracy.checksum(x),
        "reference": accuracy.checksum(ref),
    }
    ev.check(fixture == check.FIXTURE, "Changed full vocabulary rows")
    del raw
    context, handles, launch = runner.front
    name = "vocab12_d32"
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    outputs = {}
    times = []
    grids = {tag: [] for tag in check.WIDE}

    def observe(fn, blocks, threads, *args, rows=1, control=None):
        ev.check(
            fn is handles[name] and rows == 97 and control is None,
            "Unexpected projection launch",
        )
        f, b, t, _ = effective(label, fn, blocks, threads, old)
        if torch.cuda.is_current_stream_capturing():
            grids[label].append([name, b, rows, t])
        launch(f, b, t, *args, rows=rows)

    binding = (context, handles, observe)
    with torch.cuda.stream(stream):
        for label in check.WIDE:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = torch.cat(
                    [pairs._vocab12(binding, part, weight) for part in x.split(32)]
                )
            graphs[label] = (graph, y)
            y.fill_(float("nan"))
            graph.replay()
            ev.check(
                torch.equal(y.view(torch.int16), ref.view(torch.int16)),
                "Changed full vocabulary projection",
            )
            outputs[label] = accuracy.checksum(y)
            for _ in range(3):
                graph.replay()
        for tag in (check.WIDE + check.WIDE[::-1]) * 6:
            graph, y = graphs[tag]
            start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            y.fill_(float("nan"))
            start.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            times.append([tag, round(start.elapsed_time(stop) * 1e6)])
            ev.check(
                torch.equal(y.view(torch.int16), ref.view(torch.int16)), "Stale output"
            )
    torch.cuda.current_stream().wait_stream(stream)
    data = {
        "fixture": fixture,
        "elements": ref.numel(),
        "events": times,
        "outputs": outputs,
        "grids": grids,
    }
    print("projection", check.micro(data), flush=True)
    return data


def capture(api, att, runner, head, period, *, old=None):
    context, functions, run = runner.front
    names = {id(functions[k]): k for k in ("vocab12_d32", "project12_k2048_d16")}
    payload = runner.model.lm_head.packed.low
    current = hashlib.sha256(
        Path(api.front.__file__).with_name("device.ptx").read_bytes()
    ).hexdigest()
    grid = []
    modules = []

    def hook(fn, blocks, threads, *args, rows=1, control=None):
        if (
            id(fn) in names
            and args[1] is payload
            and torch.cuda.is_current_stream_capturing()
        ):
            name = names[id(fn)]
            digest = current
            if name == "vocab12_d32":
                fn, blocks, threads, digest = effective(
                    head, fn, blocks, threads, old, current=current
                )
            modules.append(digest)
            grid.append([name, blocks, rows, threads])
        return run(fn, blocks, threads, *args, rows=rows, control=control)

    start = r.clock()
    policy = att.rust_batch_state(period=period, warps=16) if period else nullcontext()
    with (
        patch.object(runner, "front", (context, functions, hook)),
        policy,
        api.front.observe(graph_only=True) as hits,
    ):
        worker = runner.batch(
            128,
            expert_tile=32,
            attn_tile=32,
            rust_mixer=True,
            rust_screen=head == "shortlist",
            rust_vocab32=head == "d32" or head in check.WIDE or head in check.PROMPTS,
        )
    if head in check.PROMPTS and head != "plain8":
        worker.set_prefill_group(check.PROMPTS[head], projections="bf16-cut")
    else:
        worker.set_prefill_group(8)
    plan = worker._state_plan
    row = {
        "head": head,
        "period": plan.period if plan else 0,
        "setup_ns": r.clock() - start,
        "vocab_grid": grid,
        "vocab_ptx": modules,
        "delta_grid": dict(plan.calls) if plan else {},
        "pending": worker.pending_state_bytes,
        "experts": [k for k in hits if k.startswith("capture_")],
        "mixers": [k for k in hits if k.startswith("mixer_")],
        "panels": [k for k in hits if k.startswith("panel_")],
    }
    print(
        "graph",
        head,
        period,
        grid[:1],
        len(grid),
        row["delta_grid"],
        len(row["mixers"]),
        len(row["panels"]),
        flush=True,
    )
    check.audit_graph(row, head, period)
    return worker, row


def clean(worker):
    plan = worker._state_plan
    if plan is not None:
        ev.check(
            plan.depth == 0 and plan.command.item() == plan.mode == plan.limit,
            "Uncommitted state at release",
        )


def run_one(api, att, runner, work, fixed, i, head, period, *, old=None):
    torch.cuda.reset_peak_memory_stats()
    worker, row = capture(api, att, runner, head, period, old=old)
    ids = check.requests(i)
    with api.front.observe() as hits:
        proof = trial.proof(worker, ids, work, fixed)
    clean(worker)
    row.update(step=i, proof=ev.fingerprint(proof), plans=hits.count("prompt_plan"))
    if head in check.PROMPTS:
        from importlib import import_module

        group = import_module(api.__name__ + ".prefill_group")
        row["groups"] = [
            b - a
            for a, b in group.spans(
                [fixed[k]["prompt"] for k in ids], worker.prefill_group
            )
        ]
        row["joined"] = {k: hits.count(k) for k in check.EVENTS}
        check.admissions(row, [fixed[k] for k in ids])
    print("proved", i, len(proof), row["plans"], flush=True)
    prompts = [work[j].input_ids for j in ids]
    before = runner.head.projected if runner.head else 0
    torch.cuda.synchronize()
    start = r.clock()
    outputs, _ = worker.generate(prompts, check.COUNT, fixed=True)
    torch.cuda.synchronize()
    stop = r.clock()
    clean(worker)
    events = worker.arrivals
    ev.check(len(events) == check.COUNT, "Wrong number of callbacks")
    row.update(
        timed={
            "requests": ids,
            "count": check.COUNT,
            "ttft_ms": (events[0] - start) / 1e6,
            "total_ms": (stop - start) / 1e6,
            "decode_ms": (events[-1] - events[0]) / 1e6,
            "output_sha256": [accuracy.digest(v) for v in outputs],
        },
        screened=runner.head.projected - before if runner.head else 0,
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )
    check.trial(row, head, period, i, fixed)
    print(
        "timed", i, head, period, row["timed"]["total_ms"], row["reserved"], flush=True
    )
    return row


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / (a.mode + ".json")
    ev.check(not dest.exists(), "Choose a fresh path")
    refs = check.inputs(a)
    target, answers, proofs, fixed = refs
    tok, work = trial.inputs(a.root, answers, check.original.selected())
    api, _, att, rms = dash.modules()
    d = r.environment(
        [retrieval_check.source(n) for n in sorted(check.sources(a.mode))]
    )
    if a.mode == "admit":
        d["sources"] = {
            name: d["sources"][Path(name).name] for name in check.sources(a.mode)
        }
    d.update(
        profile="lossless-plus",
        references=proofs,
        answers=answers["verified"],
        mode=a.mode,
        settings=check.settings(a.mode),
        mapped_grams=True,
        runs=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    model = api.load_lossless(
        a.root, dense="extended", rust_pack=True, mapped_grams=True
    )
    api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    accelerated.release()
    with api.decoder(model, att, rms=rms, **d["settings"]) as runner:
        ev.check(
            (runner.head is None) == (a.mode != "screen") and runner.predictor is None,
            "Unexpected draft or head",
        )
        d["screen_bytes"] = runner.head.index.nbytes if runner.head else 0
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, target["traces"], "Serial lossless control")
        d["traces"] = ev.fingerprint(stamp)
        module = old = None
        if a.mode == "exchange":
            module, old = before(api, d)
            d["projection"] = measure(api, runner, old)
        for i, (head, period) in enumerate(check.order(a.mode)):
            accelerated.release()
            d["runs"].append(
                run_one(api, att, runner, work, fixed, i, head, period, old=old)
            )
        del module
    d["verified"] = ev.fingerprint(d)
    print(check.audit(d, a.mode, refs, True), flush=True)
    r.save(dest, d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("mode", choices=check.ARMS)
    p.set_defaults(git=True)
    run(p.parse_args())
