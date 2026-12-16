"""ABBA on the 64 independent requests originally collected in many_run.py."""

import argparse
import importlib
from pathlib import Path

import torch

import batch_run as client
import evidence as ev
import many_check as many
import many_run as trial
import prefill_group_check as check
import record as r
import study
import summarize


def run(a):
    dest = a.out / "fixed.json"
    ev.check(not dest.exists(), "Choose a new output directory")
    r.setup()
    base, target, answers = many.controls(a.records, a.holdout, True)
    native = ev.read(a.many / "reference.json")
    many.audit_reference(native, base, answers, True)
    data = r.environment(
        [summarize.SOURCES.get(k, ev.HERE) / k for k in sorted(check.SOURCES)]
    )
    data.update(
        profile=target["profile"],
        traces_sha256=ev.fingerprint(target["traces"]),
        answers_sha256=answers["verified"],
        reference_sha256=native["verified"],
        build={
            p.name: study.experiment.check_build(p)
            for p in (ev.HERE, summarize.ATTN, summarize.RMS)
        },
    )
    tok, work = trial.inputs(a.root, answers, many.selected())
    fixed = native["fixed"]

    def capture(api, runner):
        front = importlib.import_module(api.__name__ + ".front")
        policy = importlib.import_module(api.__name__ + ".prefill_group")
        start = r.clock()
        group = runner.batch(many.N)
        at = r.clock()
        group.set_prefill_group(8)
        data.update(
            prepare_s=(at - start) / 1e9,
            qualify_s=(r.clock() - at) / 1e9,
            slots=group.width,
            combined=group.combine_experts,
        )
        for step, width in enumerate(check.ORDER):
            indices = check.indices(step)
            group.set_prefill_group(width)
            torch.cuda.reset_peak_memory_stats()
            print("proof", step, width, flush=True)
            with front.observe() as hits:
                traces = trial.proof(group, indices, work, fixed)
            before = runner.head.projected
            timed = client.timed(group, indices, work, fixed)
            spans = policy.spans(
                [work[i].input_ids.size(1) for i in indices], group.prefill_group
            )
            row = {
                "step": step,
                "group": group.prefill_group,
                "routed": hits.count("routed"),
                "plans": hits.count("prompt_plan"),
                "groups": [b - a for a, b in spans],
                "full": ev.fingerprint(traces),
                "screened": runner.head.projected - before,
                "timed": [timed],
                "peak_bytes": torch.cuda.max_memory_allocated(),
            }
            check.verify_row(row, fixed, step, data["storage"]["total"])
            data["runs"].append(row)
            print(
                "timed",
                step,
                width,
                row["routed"],
                timed["ttft_ms"],
                timed["total_ms"],
                flush=True,
            )

    trial.measured(a, tok, data, target, capture)
    data["verified"] = ev.fingerprint(data)
    check.report(data, native, base, target, answers, git=True)
    r.save(dest, data)
    print("verified", data["verified"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "records", "private", "holdout", "many", "out"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
