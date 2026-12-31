"""Run and audit token-locked peers on identical public and held-out inputs."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import answer_time
import engines
import evidence as ev
import external_eval
import external_summary
import holdout
import sparkles_check as other
import trace_check


def audit(d, mode, panel, *, git, engine, meter, provenance):
    other.seal(d)
    reference, stock = other.controls(panel)
    trace_check.environment(d, reference)
    provenance(d, mode, git)
    ev.check(type(d["load_ns"]) is int and d["load_ns"] > 0, "Invalid model load")
    for key in ("start", "end"):
        meter(d[key], mode, stock[0], 64)
        ev.check(d[key]["prompt_tokens"] == stock[0]["prompt_tokens"], "Wrong warmup")
    for m, r in zip(d["public"], stock, strict=True):
        meter(m, mode, r, 512)
        ev.check(
            all(m[k] == r[k] for k in ("input_sha256", "tag", "kind", "prompt_tokens")),
            "Different public prompt",
        )
        if m["output_sha256"] == r["output_sha256"]:
            ev.check(m["output_tokens"] == r["output_tokens"], "Wrong public count")
    labels = d["answers"]
    other.seal(labels)
    ev.check(
        labels["drivers"] == {k: d["sources"][k] for k in other.GRADERS}
        and labels["setup"] == d["setup"]
        and labels["engine"] == engine + "-" + mode
        and labels["input_ids"] == holdout.INPUT_SHA,
        "Changed evaluation",
    )
    ev.sha(labels["workload"])
    result = external_summary.compare(labels["results"], reference["results"])
    for m, r in zip(d["clocks"], labels["results"], strict=True):
        meter(m, mode, r, holdout.LIMITS[r["task"]])
        other.compare_timing(m, r)
    if mode != "base":
        for cohort in (d["public"], d["clocks"]):
            ev.check(sum(m["accepted"] for m in cohort) > 0, "Draft never used")
    return result


def regrade(d, mode, root, private, source):
    ev.check(
        external_summary.grade(root, private / (mode + ".json")) == d["answers"],
        "Regrade differs",
    )
    for r, m in zip(external_eval.prepare(root), d["clocks"], strict=True):
        ev.check(len(r["ids"]) == m["prompt_tokens"], "Changed request length")
    public = engines.workload(root, source)["public"]["samples"]
    anchor = dict(public[0], n=64)
    for row, sample, stats in zip(
        [anchor, *public, anchor],
        ev.read(private / (mode + "-public.json")),
        [d["start"], *d["public"], d["end"]],
        strict=True,
    ):
        external_eval.check(row, sample)
        ids = sample["output"]
        ev.check(
            stats["output_sha256"] == engines.digest(ids)
            and stats["prompt_tokens"] == len(row["ids"])
            and stats["output_tokens"] == len(ids)
            and stats["total_ns"] / 1e6 == sample["total_ms"]
            and stats["eos"] == (ids[-1] in engines.STOPS),
            "Different public sequence",
        )


def report(a, *, engine, modes, audit, stats):
    base, stock = other.controls(a.panel)
    controls = other.controls_with_time(base, a.panel, a.git)
    detail = {}
    summary = []
    public = []
    signatures = []
    series = {}
    for name in ("reference", "ring-mid"):
        labels, timers = controls[name]
        series[name] = (labels, [m["total_ns"] / 1e6 for m in timers])
    peer = ev.read(a.panel / "sparkles" / "df.json")
    other.audit(peer, "df", a.panel, git=a.git)
    series["sparkles-df"] = (
        peer["answers"]["results"],
        [m["total_ns"] / 1e6 for m in peer["clocks"]],
    )
    for mode in modes:
        d = ev.read(a.folder / (mode + ".json"))
        detail[mode] = audit(d, mode, a.panel, git=a.git)
        if a.regrade:
            regrade(d, mode, *a.regrade)
        signatures.append(
            (
                d["setup"]["build"],
                d["sources"],
                d["commit"],
                d["answers"]["workload"],
                [m["prompt_tokens"] for m in d["clocks"]],
            )
        )
        detail[mode]["anchor_same"] = (
            d["start"]["output_sha256"] == d["end"]["output_sha256"]
        )
        for kind in ("all", *sorted({r["kind"] for r in stock})):
            pairs = [
                (x, y)
                for x, y in zip(d["public"], stock, strict=True)
                if kind == "all" or x["kind"] == kind
            ]
            public.append(
                {
                    "mode": mode,
                    "kind": kind,
                    **stats([x for x, _ in pairs]),
                    "matching_bf16": sum(
                        x["output_sha256"] == y["output_sha256"] for x, y in pairs
                    ),
                }
            )
        labels = d["answers"]["results"]
        ms = [m["total_ns"] / 1e6 for m in d["clocks"]]
        series[engine + "-" + mode] = (labels, ms)
        for task in answer_time.TASKS:
            rows = [
                m
                for m, r in zip(d["clocks"], labels, strict=True)
                if task == "all" or r["task"] == task
            ]
            summary.append(
                {
                    "mode": mode,
                    "task": task,
                    **answer_time.measure(base["results"], labels, ms, task),
                    **stats(rows),
                }
            )
    ev.check(
        all(sig == signatures[0] for sig in signatures),
        "Cross-mode provenance mismatch",
    )
    core = series[engine + "-base"][0]
    for mode in modes:
        if mode == "base":
            continue
        values = series[engine + "-" + mode][0]
        detail[mode]["versus_base"] = {
            "same_ids": sum(
                x["output_sha256"] == y["output_sha256"]
                for x, y in zip(core, values, strict=True)
            ),
            **ev.transitions(core, values),
        }
    detail["versus_w3"] = answer_time.gains(
        {
            "reference": series["ring-mid"],
            **{k: v for k, v in series.items() if k != "reference"},
        }
    )
    for name, s in (
        ("summary.csv", other.table(summary)),
        ("public.csv", other.table(public)),
        (
            "comparisons.json",
            json.dumps(detail, indent=2, allow_nan=False, sort_keys=True) + "\n",
        ),
    ):
        dst = a.folder / name
        if a.write:
            dst.write_bytes(s.encode())
        ev.check(dst.read_bytes() == s.encode(), "Stale " + name)
    print("Verified", engine, len(modes), "modes x 24 + 450 outputs")


def collect(a, *, engine, check, setup, session):
    import record
    import retrieval_check

    os.umask(0o077)
    a.private.mkdir(exist_ok=True, parents=True)
    a.out.mkdir(exist_ok=True, parents=True)
    out = a.out / (a.mode + ".json")
    ev.check(not out.exists(), "Select a fresh folder")
    record.setup()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ev.ROOT, text=True
    ).strip()
    ev.check(
        not subprocess.check_output(["git", "status", "--porcelain"], cwd=ev.ROOT),
        "Dirty checkout",
    )
    inputs = engines.workload(a.root, a.source)["public"]["samples"]
    held = external_eval.prepare(a.root)
    data = record.environment(
        [retrieval_check.source(n) for n in sorted(check.SOURCES)]
    )
    data.update(commit=revision, setup=setup(a), public=[], clocks=[])
    check.provenance(data, a.mode, True)
    print("verified files", a.mode, flush=True)
    anchor = dict(inputs[0], n=64)
    with session(a) as (load, request):
        data["load_ns"] = load
        start, first = request(anchor)
        print("anchor", a.mode, first["output_tokens"], first["total_ns"], flush=True)
        public = [start]
        data["start"] = first
        for x in inputs:
            sample, meter = request(x)
            data["public"].append(
                {**meter, **{k: x[k] for k in ("input_sha256", "tag", "kind")}}
            )
            public.append(sample)
            print(
                x["tag"],
                meter["output_tokens"],
                round(meter["total_ns"] / 1e6, 1),
                flush=True,
            )
        raw = {
            "drivers": external_eval.source(),
            "engine": engine + "-" + a.mode,
            "setup": data["setup"],
            "workload": engines.digest(held),
            "samples": [],
        }
        for i, x in enumerate(held, 1):
            sample, meter = request(x)
            raw["samples"].append(sample)
            data["clocks"].append(meter)
            if i % 50 == 0:
                print("holdout", i, flush=True)
        final, last = request(anchor)
        data["end"] = last
        public.append(final)
        external_eval.save(a.private / (a.mode + "-public.json"), public)
        private = a.private / (a.mode + ".json")
        external_eval.save(private, raw)
    data["answers"] = external_summary.grade(a.root, private)
    data["verified"] = ev.fingerprint(data)
    record.save(a.private / (a.mode + "-audit.json"), data)
    check.audit(data, a.mode, a.panel, git=True)
    record.save(out, data)
    print("verified", a.mode, data["verified"], flush=True)


def args(description, modes):
    p = argparse.ArgumentParser(description=description)
    for field in (
        "root",
        "source",
        "target",
        "draft",
        "bin",
        "panel",
        "private",
        "out",
    ):
        p.add_argument(field, type=Path)
    p.add_argument("mode", choices=modes)
    return p.parse_args()
