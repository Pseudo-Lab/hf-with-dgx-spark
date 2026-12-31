"""Compare independent greedy W3 and CUDA Rust MTP7 before accepting timings."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch

import compact_mtp_run
import dash_run
import expert_answers_check as check
import expert_factors_apply as patch
import h16_run
import holdout
import lane_draft_run
import many_run
import nested_run
import record as r
import retrieval_check
import search_check
import study
from expert_answers_check import ev


def prove(d, worker, tok, work, cases, baseline):
    rows = []
    for j in range(0, len(work), 25):
        sl = slice(j, j + 25)
        fresh = nested_run.proof(worker, tok, work[sl], cases, check.INDICES[sl])
        if baseline is not None:
            study.equal(
                fresh,
                baseline["answers"][sl],
                "Different logits, grade, tokens or cache",
            )
        rows.extend(fresh)
        print(
            "proof",
            d["profile"],
            d["phase"],
            len(rows),
            sum(x["result"]["correct"] for x in rows),
            flush=True,
        )
    d["proof"] = ev.fingerprint(rows)
    if baseline is None:
        d["answers"] = rows
    return rows


def timed(d, worker, tok, work, verified):
    for x in r.inputs(tok).values():
        worker.generate(x.input_ids, 32, streamer=r.b.TokenTimer())
    for j, (x, row) in enumerate(zip(work, verified, strict=True), 1):
        d["timed"].append(lane_draft_run.timed(worker, x.input_ids, row, True))
        if not j % 25:
            print(
                "timed",
                d["profile"],
                d["phase"],
                j,
                sum(t["total_ns"] for t in d["timed"]) / 1e9,
                flush=True,
            )


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(parents=True, exist_ok=True)
    path = a.folder / (a.profile + "-" + a.phase + ".json")
    pending = path.with_suffix(".pending")
    ev.check(not path.exists() and not pending.exists(), "Choose a new output")
    _, labels = check.controls(a.inputs, True)
    active = a.phase != "plain"
    cfg = check.config(active)
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        phase=a.phase,
        inputs=holdout.INPUT_SHA,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        controls={k: v["verified"] for k, v in labels.items()},
        config=cfg,
        timed=[],
        proof=None,
    )
    baseline = None
    if a.phase != "draft":
        baseline = ev.read(a.folder / (a.profile + "-draft.json"))
        check.audit(baseline, a.inputs, a.profile, "draft", True)
        d["baseline"] = baseline["verified"]
        study.equal(d["build"], baseline["build"], "Changed build")
    api, binary, att, rms = dash_run.modules()
    tok, work = many_run.inputs(a.root, labels["reference"], check.INDICES)
    cases = list(holdout.questions(r.q))
    torch.cuda.reset_peak_memory_stats()
    model, d["installation"] = patch.load(api, a.root, a.private, a.inputs, a.profile)
    check.quality.install(d["installation"], a.profile, a.inputs, True)
    api.prepare_(model, rust_w3=active)
    d["rust_matrices"] = sum(
        getattr(w, "rust_w3", False) for w in h16_run.matrices(model)
    )
    ctx = (
        api.load_mtp(
            a.root,
            depth=cfg["depth"],
            adaptive=True,
            binary=binary,
            projection_bits=tuple(cfg["bits"]),
            **cfg["flags"],
        )
        if active
        else None
    )
    d["layout"] = (
        compact_mtp_run.projection(ctx, cfg["flags"]["ko_prefix"]) if active else None
    )
    with ExitStack() as entered:
        with api.front.observe(graph_only=True) as hits:
            worker = entered.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    accelerated=True,
                    draft=ctx,
                    capacity=2048,
                    retain_prefill=True,
                    **cfg["settings"],
                )
            )
        if active:
            worker.enable_suffix(wide=True, series=cfg["series"])
        ev.check(
            worker.head is None and (worker.predictor is not None) == active,
            "Wrong verifier",
        )
        d["calls"] = [
            k
            for k in hits
            if k in ("w3_up", "w3_down", "tc_up", "tc_down", "tc2_up", "tc2_down")
            and (active or k.startswith("w3_"))
        ]
        print(
            "captures",
            a.profile,
            a.phase,
            d["rust_matrices"],
            len(d["calls"]),
            d["calls"][:2],
            flush=True,
        )
        check.graphs(d, active)
        d["traces"] = r.runner_stamp(worker, tok)
        if baseline is not None:
            study.equal(
                d["traces"],
                baseline["traces"],
                "Different raw or processed logits, tokens or cache",
            )
        rows = (
            baseline["answers"]
            if a.phase == "repeat"
            else prove(d, worker, tok, work, cases, baseline)
        )
        if active:
            timed(d, worker, tok, work, rows)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(
        check.audit(ev.read(pending), a.inputs, a.profile, a.phase, True, baseline),
        flush=True,
    )
    pending.rename(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.add_argument("phase", choices=check.ORDER)
    run(p.parse_args())
