"""Audit paired GB10 timings, termination and independent answer grades.

Run with standard Python to check the published records. With --regrade,
also reconstruct every input and grade the private sequences locally.
"""

import argparse
import csv
import io
import json
import re
import statistics
from pathlib import Path

import answer_time
import engines
import evidence as ev
import external_eval
import external_summary
import h16_answers_check as prior
import holdout
import retrieval_check
import sparkles_build as build
import summarize
import trace_check

MODES = ("base", "mtp", "df")
PACK = "9d194c4f291b8f776d1e8aa811b168bdd5c3aa5e"
MODEL = "qwen4_recipe_b_plus_h2.q4gb10"
PLE = "qwen4_ple_fp8.bin"
FILES = {
    MODEL: [
        21727710976,
        "dca376531e59e970a929d47bf377885c8c2cbc02c795e402a1d240a7c3005473",
    ],
    PLE: [
        20800470016,
        "713184152434fb6782c2a49c62c7b16b47f6a3b1da8e281a0d0ef88ea652115a",
    ],
    "config.json": [
        2072,
        "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
    ],
    "model.safetensors": [
        790326352,
        "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
    ],
}
STATS = (
    "drafted",
    "accepted",
    "cycles",
    "dflash2_hits",
    "suffix_hits",
    "mtp_fallback_hits",
)
GRADERS = {
    "external_eval.py",
    "engines.py",
    "external_summary.py",
    "grading.py",
    "holdout.py",
}
SOURCES = GRADERS | {
    "sparkles_run.py",
    "sparkles_check.py",
    "sparkles_build.py",
    "sparkles_driver.cpp",
    "record.py",
    "public_suite.py",
    "benchmark_model.py",
    "quality.py",
    "community.py",
}
PUBLIC = "fdf95b7df8b033fb399b55adceb3e8017fc13c765a7ef35451585b6e69d2c188"
HOLDOUT = "0c8dc07c5d64a0a775f302a85b9651c37abccf58989d8f79a4b6a777497c92b3"


def seal(data):
    actual = ev.fingerprint({k: v for k, v in data.items() if k != "verified"})
    ev.check(data["verified"] == actual, "Changed record")
    return actual


def controls(panel):
    reference = ev.read(panel / "holdout/reference.json")
    public = ev.read(panel / "public-reference.json")
    ev.check(
        seal(public) == PUBLIC and seal(reference) == HOLDOUT, "Unexpected controls"
    )
    return reference, public["public"]["samples"]


def settings(data, mode, git):
    rev = data["commit"]
    sources = data["sources"]
    ev.check(
        re.fullmatch("[0-9a-f]{40}", rev) and sources.keys() == SOURCES,
        "Missing provenance",
    )
    for name, digest in sources.items():
        ev.sha(digest)
        if git:
            ev.check(
                summarize.historical(rev, retrieval_check.source(name)) == digest,
                "Changed " + name,
            )
    setup = data["setup"]
    meta = setup["build"]
    ev.check(
        mode in MODES
        and setup
        == {
            "build": meta,
            "pack": PACK,
            "files": FILES,
            "draft": engines.VDRAFT if mode == "df" else None,
            "mode": mode,
            "context": 4096,
            "prefill_chunk": 2048,
        }
        and meta["machine"] == data["arch"] == "aarch64"
        and meta["revision"] == build.UPSTREAM
        and "cuda_13.5." in meta["compiler"]
        and meta["driver"] == sources["sparkles_driver.cpp"]
        and meta["builder"] == sources["sparkles_build.py"]
        and meta["objects"].keys() == set(build.OBJECTS),
        "Changed engine, compiler or weights",
    )
    for digest in (meta["binary"], meta["cli"], *meta["objects"].values()):
        ev.sha(digest)
    ev.check(ev.finite(data["load_s"]) and data["load_s"] > 0, "Invalid load duration")


def meter(m, mode, expected, limit):
    n = m["output_tokens"]
    p = m["prompt_tokens"]
    ev.sha(m["output_sha256"])
    ev.check(
        m["ids_sha256"] == expected["ids_sha256"]
        and type(p) is int
        and 0 < p <= 4096 - limit
        and type(n) is int
        and 0 < n <= limit
        and type(m["eos"]) is bool
        and (n == limit or m["eos"]),
        "Different prompt or premature stop",
    )
    total = m["total_ns"]
    ev.check(
        type(total) is int
        and total > 0
        and all(
            ev.finite(m[k]) and m[k] >= 0
            for k in ("prefill_ms", "decode_ms", "capture_ms", "peak_gb")
        )
        and m["prefill_ms"] > 0
        and (n == 1 or m["decode_ms"] > 0)
        and m["prefill_ms"] + m["decode_ms"] <= total / 1e6 + 0.001,
        "Inconsistent request clocks",
    )
    ev.check(
        all(type(m[k]) is int and m[k] >= 0 for k in STATS)
        and m["accepted"] <= m["drafted"]
        and (mode != "base" or not any(m[k] for k in STATS))
        and (mode == "df" or not any(m[k] for k in STATS[3:])),
        "Invalid draft counters",
    )


def compare_timing(actual, label):
    ev.check(
        all(actual[k] == label[k] for k in ("ids_sha256", "output_sha256", "eos"))
        and actual["output_tokens"] == label["length"]
        and actual["total_ns"] / 1e6 == label["total_ms"],
        "Clock does not describe the graded sequence",
    )


def audit(data, mode, panel, *, git):
    seal(data)
    reference, stock = controls(panel)
    trace_check.environment(data, reference)
    settings(data, mode, git)
    first = data["cli"]
    for anchor in (first, data["again"]):
        meter(anchor, mode, stock[0], 64)
        ev.check(
            anchor["prompt_tokens"] == stock[0]["prompt_tokens"]
            and anchor["output_sha256"] == first["cli_sha256"]
            and (anchor["output_tokens"], anchor["eos"])
            == (first["output_tokens"], first["eos"]),
            "CLI or post-reuse output mismatch",
        )
    for m, r in zip(data["public"], stock, strict=True):
        meter(m, mode, r, 512)
        ev.check(
            all(m[k] == r[k] for k in ("tag", "kind", "input_sha256", "prompt_tokens")),
            "Different public panel",
        )
        if m["output_sha256"] == r["output_sha256"]:
            ev.check(m["output_tokens"] == r["output_tokens"], "Contradictory length")
    labels = data["answers"]
    seal(labels)
    ev.check(
        labels["drivers"] == {k: data["sources"][k] for k in GRADERS}
        and labels["engine"] == "sparkles-" + mode
        and labels["setup"] == data["setup"]
        and labels["input_ids"] == holdout.INPUT_SHA,
        "Mixed evaluation",
    )
    ev.sha(labels["workload"])
    results = external_summary.compare(labels["results"], reference["results"])
    for m, row in zip(data["clocks"], labels["results"], strict=True):
        meter(m, mode, row, holdout.LIMITS[row["task"]])
        compare_timing(m, row)
    active = {"mtp": "cycles", "df": "dflash2_hits"}.get(mode)
    if active:
        for cohort in (data["public"], data["clocks"]):
            ev.check(sum(r[active] for r in cohort) > 0, "Speculation inactive")
    return results


def regrade(data, mode, root, private, source):
    p = private / (mode + ".json")
    raw = ev.read(p)
    ev.check(
        external_summary.grade(root, p) == data["answers"], "Different private grades"
    )
    for m, s in zip(data["clocks"], external_eval.prepare(root), strict=True):
        ev.check(m["prompt_tokens"] == len(s["ids"]), "Changed held-out length")
    public = engines.workload(root, source)["public"]["samples"]
    anchor = dict(public[0], n=64)
    file = ev.read(private / (mode + "-public.json"))
    ev.check(
        engines.digest(file["cli"]) == data["cli"]["cli_sha256"],
        "Changed original CLI IDs",
    )
    for result, row, m in zip(
        file["samples"],
        [anchor, *public, anchor],
        [data["cli"], *data["public"], data["again"]],
        strict=True,
    ):
        external_eval.check(row, result)
        out = result["output"]
        ev.check(
            m["ids_sha256"] == row["ids_sha256"]
            and m["prompt_tokens"] == len(row["ids"])
            and m["total_ns"] / 1e6 == result["total_ms"]
            and m["output_sha256"] == engines.digest(out)
            and m["output_tokens"] == len(out)
            and m["eos"] == (out[-1] in engines.STOPS),
            "Changed public output",
        )
    ev.check(len(raw["samples"]) == 450, "Incomplete private cohort")


def aggregate(rows):
    more = sum(r["output_tokens"] - 1 for r in rows)
    ms = sum(r["decode_ms"] for r in rows)
    return {
        "engine_decode_tok_s": more * 1000 / ms if ms else None,
        "graph_ms": sum(r["capture_ms"] for r in rows),
        **{k: sum(r[k] for r in rows) for k in STATS},
    }


def public_row(name, kind, rows, stock):
    selected = [
        (r, s)
        for r, s in zip(rows, stock, strict=True)
        if kind == "all" or r["kind"] == kind
    ]
    items = [r for r, _ in selected]
    total = sum(r["total_ns"] for r in items) * 1e-9
    tokens = sum(r["output_tokens"] for r in items)
    speeds = [
        (r["output_tokens"] - 1) * 1000 / r["decode_ms"]
        for r in items
        if r["output_tokens"] > 1
    ]
    return {
        "mode": name,
        "kind": kind,
        "requests": len(items),
        "tokens": tokens,
        "at_limit": sum(r["output_tokens"] == 512 for r in items),
        "matching_bf16": sum(
            r["output_sha256"] == s["output_sha256"] for r, s in selected
        ),
        "wall_seconds": total,
        "wall_tok_s": tokens / total,
        "median_engine_decode_tok_s": statistics.median(speeds) if speeds else None,
        **aggregate(items),
    }


def controls_with_time(base, panel, git):
    records = panel / "lowbit"
    controls = prior.reference_times(base, records, panel, git)
    for name in ("ring-mid", "parity-h16"):
        control, labels = prior.paired_control(
            panel / "parity-model", name, records, base, git
        )
        record = ev.read(panel / "h16-answers" / (name + ".json"))
        prior.audit(record, control, labels, git=git)
        controls[name] = labels["results"], record["timed"]
    return controls


def table(rows):
    buf = io.StringIO()
    columns = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def report(folder, panel, *, git, write, private=None):
    base, stock = controls(panel)
    detail = {}
    series = controls_with_time(base, panel, git)
    public = []
    target = base["results"]
    anchor = None
    for mode in MODES:
        data = ev.read(folder / (mode + ".json"))
        name = "sparkles-" + mode
        detail[name] = audit(data, mode, panel, git=git)
        if private:
            regrade(data, mode, *private)
        signature = (
            data["setup"]["build"],
            data["sources"],
            data["commit"],
            data["answers"]["workload"],
            [r["prompt_tokens"] for r in data["clocks"]],
        )
        if anchor is None:
            anchor = signature
        ev.check(signature == anchor, "Changed engine, prompts or runner across modes")
        series[name] = data["answers"]["results"], data["clocks"]
        for k in ("all", *sorted({r["kind"] for r in stock})):
            public.append(public_row(name, k, data["public"], stock))
    rows = []
    paired = {}
    for name, (labels, clocks) in series.items():
        peer = name.startswith("sparkles-")
        ms = [r["total_ns"] / 1e6 for r in clocks]
        paired[name] = labels, ms
        for task in answer_time.TASKS:
            cells = answer_time.measure(
                target, labels, ms, task, None if peer else clocks
            )
            if peer:
                cells.update(
                    aggregate(
                        [
                            r
                            for r, label in zip(clocks, labels, strict=True)
                            if task == "all" or label["task"] == task
                        ]
                    )
                )
            rows.append({"mode": name, "task": task, **cells})
    detail["versus_bf16"] = answer_time.gains(paired)
    detail["versus_w3"] = answer_time.gains(
        {
            "reference": paired["ring-mid"],
            **{k: v for k, v in paired.items() if k.startswith("sparkles-")},
        }
    )
    detail["within_pack"] = {}
    base_rows = series["sparkles-base"][0]
    for mode in ("mtp", "df"):
        alt = series["sparkles-" + mode][0]
        detail["within_pack"][mode] = {
            "same_ids": sum(
                r["output_sha256"] == s["output_sha256"]
                for r, s in zip(base_rows, alt, strict=True)
            ),
            **ev.transitions(base_rows, alt),
        }
    for filename, s in (
        ("summary.csv", table(rows)),
        ("public.csv", table(public)),
        (
            "comparisons.json",
            json.dumps(detail, allow_nan=False, indent=2, sort_keys=True) + "\n",
        ),
    ):
        dest = folder / filename
        if write:
            dest.write_text(s, encoding="utf-8")
        else:
            ev.check(s == dest.read_text(encoding="utf-8"), "Stale " + filename)
    print(
        "Verified Sparkles",
        len(MODES),
        "modes x",
        len(stock),
        "+",
        len(target),
        "requests",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ev.OUT.parent / "sparkles")
    p.add_argument("--panel", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument(
        "--regrade", type=Path, nargs=3, metavar=("ROOT", "PRIVATE", "SUITE")
    )
    args = p.parse_args()
    report(
        args.folder, args.panel, git=args.git, write=args.write, private=args.regrade
    )
