"""Keep one 128-slot decoder and switch prefill job order and final-head sharing."""

import argparse
import importlib
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

import batch_run as client
import evidence as ev
import many_check as many
import many_run as trial
import prefill_order_check as check
import record as r
import study
import summarize


class Observer:
    """For proof only. Save counts and digests, no prompts or activation values."""

    def __init__(self, schedule, cluster):
        self.schedule = schedule
        self.cluster = cluster
        self.canonical = []
        self.observed = []
        self.singles = []

    def __call__(self, ids, lengths):
        idx, plan = self.schedule(ids, lengths, cluster=self.cluster)
        offsets, jobs, sizes, _, _ = plan
        lists = [job[:size].tolist() for job, size in zip(jobs, sizes[:6], strict=True)]
        self.canonical.append(
            ev.fingerprint(
                [
                    lengths,
                    idx.tolist(),
                    offsets.tolist(),
                    [sorted(seq) for seq in lists],
                ]
            )
        )
        self.observed.append(ev.fingerprint(lists))
        self.singles.append(check.route_summary(lists))
        return idx, plan


def measure(api, runner, data, work, fixed):
    front = importlib.import_module(api.__name__ + ".front")
    pre = importlib.import_module(api.__name__ + ".prefill_group")
    start = r.clock()
    with front.observe() as calls:
        group = runner.batch(128, expert_tile=32, rust_screen=True, attn_tile=32)
    group.set_prefill_group(8)
    data.update(
        layout=[
            group.width,
            group.prefill_group,
            group.expert_tile,
            group.attn_tile,
            group.rust_screen,
        ],
        setup_s=(r.clock() - start) / 1e9,
        capture={
            "attn_tile": group.attn_tile,
            "panels": [c for c in calls if c.startswith("panel_")],
            "projections": [
                c.removeprefix("capture_") for c in calls if c.startswith("capture_")
            ],
        },
    )
    for i, code in enumerate(check.ORDER):
        indices = check.order(i)
        cluster, share = check.ARMS[code]
        watch = Observer(pre.schedule, cluster)
        schedule = partial(pre.schedule, cluster=cluster)
        heads = partial(pre._heads, share=share)
        print("proof", i, code, flush=True)
        torch.cuda.reset_peak_memory_stats()
        with (
            front.observe() as hits,
            patch.object(pre, "schedule", watch),
            patch.object(pre, "_heads", heads),
        ):
            traces = trial.proof(group, indices, work, fixed)
        seen = runner.head.projected
        wide = runner.head.wide_projected
        with (
            patch.object(pre, "schedule", schedule),
            patch.object(pre, "_heads", heads),
        ):
            result = client.timed(group, indices, work, fixed)
        spans = pre.spans(
            [work[j].input_ids.size(1) for j in indices], group.prefill_group
        )
        row = {
            "step": i,
            "arm": code,
            "cluster": cluster,
            "head": share,
            "timed": [result],
            "groups": [b - a for a, b in spans],
            "routed": hits.count("routed"),
            "plans": hits.count("prompt_plan"),
            "head_calls": hits.count("shared_prompt_head"),
            "clustered": hits.count("cluster_plan"),
            "screened": runner.head.projected - seen,
            "wide_projected": runner.head.wide_projected - wide,
            "schedule": ev.fingerprint(watch.observed),
            "canonical": ev.fingerprint(watch.canonical),
            "singles": watch.singles,
            "full": ev.fingerprint(traces),
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        check.validate(row, fixed, i, data["storage"]["total"])
        data["runs"].append(row)
        print(
            "timed",
            i,
            code,
            result["ttft_ms"],
            result["total_ms"],
            list(map(sum, zip(*watch.singles, strict=True))),
            flush=True,
        )


def run(a):
    dest = a.out / "prefill-order.json"
    ev.check(not dest.exists(), "Refusing to replace measurements")
    r.setup()
    base, target, answers = many.controls(a.records, a.holdout, True)
    old, new = ev.read(a.many / "reference.json"), ev.read(a.out / "reference.json")
    check.wide.reference(old, new, base, answers, True)
    data = r.environment(
        [summarize.SOURCES.get(k, ev.HERE) / k for k in sorted(check.SOURCES)]
    )
    data.update(
        profile=target["profile"],
        traces_sha256=ev.fingerprint(target["traces"]),
        answers_sha256=answers["verified"],
        references=[old["verified"], new["verified"]],
        build={
            p.name: study.experiment.check_build(p)
            for p in (ev.HERE, summarize.ATTN, summarize.RMS)
        },
    )
    tok, work = trial.inputs(a.root, answers, check.wide.selected())

    def capture(api, runner):
        measure(api, runner, data, work, old["fixed"] + new["fixed"])

    trial.measured(a, tok, data, target, capture)
    data["verified"] = ev.fingerprint(data)
    check.report(data, old, new, base, target, answers, git=True)
    with dest.open("x") as f:
        f.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print("verified", data["verified"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "records", "private", "holdout", "many", "out"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
