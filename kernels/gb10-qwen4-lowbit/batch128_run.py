"""Run the same Qwen4 requests in two batches of 64 or one of 128."""

import argparse
import importlib
from pathlib import Path

import torch

import accelerated
import accuracy
import batch128_check as check
import batch_check as batch
import batch_run as client
import boundary
import evidence as ev
import many_check as many
import many_run as trial
import record as r
import study
import summarize


def reference(a, tok, work, data, base):
    # Reuse the 64 existing traces. Compute the 64 disjoint ones in
    # separate serial Transformers calls with identical EOS suppression.
    model = r.b.load_model(a.root)
    study.equal(r.native_stamp(model, tok), base["traces"], "serial controls")
    data.update(selection=check.extra(), fixed=[])
    with torch.inference_mode():
        for j, x in enumerate(work):
            case = boundary.native(model, x, batch.COUNT)
            case["ids_sha256"] = accuracy.digest(x.input_ids[0].tolist())
            data["fixed"].append(case)
            print("reference", j + 1, case["prompt"], flush=True)


def measure(api, runner, data, work, fixed):
    front = importlib.import_module(api.__name__ + ".front")
    policy = importlib.import_module(api.__name__ + ".prefill_group")
    for i, width in enumerate(check.ORDER):
        accelerated.release()
        torch.cuda.reset_peak_memory_stats()
        start = r.clock()
        print("prepare", i, width, flush=True)
        group = runner.batch(width)
        group.set_prefill_group(8)
        prep = (r.clock() - start) / 1e9
        schedule = check.groups(i)
        traces = []
        spans = []
        print("proof", i, width, prep, flush=True)
        with front.observe() as hits:
            for part in schedule:
                traces.extend(trial.proof(group, part, work, fixed))
                cuts = policy.spans(
                    [work[j].input_ids.size(1) for j in part], group.prefill_group
                )
                spans.append([b - a for a, b in cuts])
        before = runner.head.projected
        timed = [client.timed(group, part, work, fixed) for part in schedule]
        row = {
            "step": i,
            "width": group.width,
            "combined": group.combine_experts,
            "prefill": group.prefill_group,
            "groups": spans,
            "plans": hits.count("prompt_plan"),
            "routed": hits.count("routed"),
            "setup_s": prep,
            "full": ev.fingerprint(traces),
            "screened": runner.head.projected - before,
            "timed": timed,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        check.check_row(row, fixed, i, data["storage"]["total"])
        data["runs"].append(row)
        print("timed", i, width, check.rates([row], width), flush=True)
        del group


def run(a):
    dest = a.out / (a.mode + ".json")
    ev.check(not dest.exists(), "Refusing to replace measurements")
    r.setup()
    base, target, answers = many.controls(a.records, a.holdout, True)
    old = ev.read(a.many / "reference.json")
    many.audit_reference(old, base, answers, True)
    collect = a.mode == "reference"
    prior = base if collect else target
    data = r.environment(
        [summarize.SOURCES.get(k, ev.HERE) / k for k in sorted(check.SOURCES)]
    )
    data.update(
        profile=prior["profile"],
        traces_sha256=ev.fingerprint(prior["traces"]),
        answers_sha256=answers["verified"],
        build={
            p.name: study.experiment.check_build(p)
            for p in (ev.HERE, summarize.ATTN, summarize.RMS)
        },
    )
    ids = check.extra() if collect else check.selected()
    tok, work = trial.inputs(a.root, answers, ids)
    ev.check(all(x.input_ids.size(1) >= 13 for x in work), "Unexpected short prompt")
    if collect:
        reference(a, tok, work, data, base)
    else:
        new = ev.read(a.out / "reference.json")
        check.reference(old, new, base, answers, True)
        data["references"] = [old["verified"], new["verified"]]
        fixed = old["fixed"] + new["fixed"]

        def capture(api, runner):
            measure(api, runner, data, work, fixed)

        trial.measured(a, tok, data, target, capture)
    data["verified"] = ev.fingerprint(data)
    if collect:
        check.reference(old, data, base, answers, True)
    else:
        check.report(data, old, new, base, target, answers, git=True)
    r.save(dest, data)
    print("verified", data["verified"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("reference", "fixed"))
    for name in ("root", "records", "private", "holdout", "many", "out"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
