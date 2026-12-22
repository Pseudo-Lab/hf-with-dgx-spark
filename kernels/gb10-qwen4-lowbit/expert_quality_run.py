"""Teacher-force the same W3 graph with original or refitted factors."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch

import basalt_quality_run as run_base
import dash_run
import expert_factors_apply as patch
import expert_quality_check as check
import record as r
import retrieval_check
import search_check
import study
from expert_quality_check import ev, q


@torch.inference_mode()
def run(a):
    r.setup()
    check.baseline(a.inputs, True)
    ref, entries = q.suite.load(a.public)
    q.reference([row[0] for row in entries])
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / (a.profile + ".json")
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Pick a fresh output")
    torch.cuda.reset_peak_memory_stats()
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        suite=q.suite.META,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        scores=[],
    )
    api, _, att, rms = dash_run.modules()
    model, d["installation"] = patch.load(api, a.root, a.private, a.inputs, a.profile)
    check.install(d["installation"], a.profile, a.inputs, True)
    api.prepare_(model, rust_w3=True)
    print("installed", a.profile, flush=True)
    with ExitStack() as stack:
        runner = stack.enter_context(
            api.decoder(
                model,
                att,
                rms=rms,
                router=True,
                capacity=2048,
                accelerated=True,
                retain_prefill=True,
                rust_gate_kv=True,
                rust_delta=True,
            )
        )
        ev.check(
            runner.predictor is None and runner.head is None, "Expected all logits"
        )
        slab = torch.empty(32 * 2**20, dtype=torch.uint8)
        for j, entry in enumerate(entries, 1):
            row = run_base.exercise(model, api, ref, entry, slab)
            q.validate_row(row, "ring-mid")
            d["scores"].append(row)
            if j == 1 or not j % 25:
                print(
                    a.profile,
                    j,
                    sum(v["answers"] for v in d["scores"]),
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    check.audit(ev.read(pending), a.inputs, a.profile, True)
    print(q.aggregate(d["scores"]), flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "public", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    run(p.parse_args())
