"""Retain every native BF16 answer, raw logit, score and cache across 128 requests."""

import argparse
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


def capture(api, att, runner, head, period):
    context, functions, run = runner.front
    names = {id(functions[k]): k for k in ("vocab12_d32", "project12_k2048_d16")}
    payload = runner.model.lm_head.packed.low
    grid = []

    def hook(fn, blocks, threads, *args, rows=1, control=None):
        if (
            id(fn) in names
            and args[1] is payload
            and torch.cuda.is_current_stream_capturing()
        ):
            grid.append([names[id(fn)], blocks, rows, threads])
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
            rust_vocab32=head == "d32",
        )
    worker.set_prefill_group(8)
    plan = worker._state_plan
    row = {
        "head": head,
        "period": plan.period if plan else 0,
        "setup_ns": r.clock() - start,
        "vocab_grid": grid,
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


def run_one(api, att, runner, work, fixed, i, head, period):
    torch.cuda.reset_peak_memory_stats()
    worker, row = capture(api, att, runner, head, period)
    ids = check.requests(i)
    with api.front.observe() as hits:
        proof = trial.proof(worker, ids, work, fixed)
    clean(worker)
    row.update(step=i, proof=ev.fingerprint(proof), plans=hits.count("prompt_plan"))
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
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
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
            (runner.head is None) == (a.mode == "full") and runner.predictor is None,
            "Unexpected draft or head",
        )
        d["screen_bytes"] = runner.head.index.nbytes if runner.head else 0
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, target["traces"], "Serial lossless control")
        d["traces"] = ev.fingerprint(stamp)
        for i, (head, period) in enumerate(check.order(a.mode)):
            accelerated.release()
            d["runs"].append(run_one(api, att, runner, work, fixed, i, head, period))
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
