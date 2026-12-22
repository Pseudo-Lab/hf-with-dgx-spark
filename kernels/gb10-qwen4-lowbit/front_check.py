"""Recompute paired expert timings and verify dispatch from router histograms."""

import argparse
import csv
import io
import re
from pathlib import Path
from statistics import median

import evidence as ev
import summarize
import trace_check

SOURCES = {
    "accuracy.py",
    "quality.py",
    "benchmark_model.py",
    "experiment.py",
    "record.py",
    "study.py",
    "evidence.py",
    "front_bench.py",
    "front_check.py",
    "summarize.py",
    "trace_check.py",
}
SLICES = (
    (100, 64),
    (240, 847),
    (8000, 3969),
    (30000, 8065),
    (70000, 16257),
    (124000, 32641),
)
LAYERS = (3, 11, 22, 39)
QUEUES = ("mid_up", "mid_down", "wide_up")
METHODS = ("prior", "rust")
ROUNDS = 8
DST = ev.OUT.parent / "front"


def order(i):
    return METHODS if i % 2 == 0 else METHODS[::-1]


def calls(hist, n):
    ev.check(
        len(hist) == 256
        and sum(hist) == 8 * n
        and all(type(k) is int and 0 <= k <= n for k in hist),
        "Invalid routes",
    )
    if n > 8192:
        return []
    return [
        label
        for label, valid in (
            ("mid_up", any(17 <= k <= 80 for k in hist)),
            ("wide_up", any(k > 80 for k in hist)),
            ("mid_down", any(17 <= k <= 32 for k in hist)),
        )
        if valid
    ]


def validate_layer(item, n):
    queues = calls(item["histogram"], n)
    ev.check(item["calls"] == [*queues, "routed"], "Wrong Rust queues")
    ev.check(len(item["inputs"]) == 3, "Missing expert inputs")
    for digest in item["inputs"]:
        ev.sha(digest)
    ev.check(
        [row["phase"] for row in item["phases"]] == ["experts", *queues, "fanout_mix"],
        "Missing measurement",
    )
    for row in item["phases"]:
        ev.sha(row["output"])
        shots = row["shots"]
        ev.check(
            [s["method"] for s in shots]
            == [k for i in range(ROUNDS) for k in order(i)],
            "Missing pairs",
        )
        for s in shots:
            peak = s["peak_bytes"]
            ev.check(ev.finite(s["ms"]) and s["ms"] > 0, "Nonpositive time")
            ev.check(
                type(peak) is int
                and peak >= (0 if row["phase"] in QUEUES else 4096 * n),
                "Invalid memory accounting",
            )


def validate(data, control, *, git):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Edited measurement",
    )
    trace_check.environment(data, control)
    builds = data["build"]
    ev.check(set(builds) == {ev.HERE.name, summarize.ATTN.name}, "Wrong builds")
    for b in builds.values():
        for key in ("kernel", "kernel-builder"):
            meta = b[key]
            ev.check(
                meta["dirty"] is False and re.fullmatch("[a-f0-9]{40}", meta["commit"]),
                "Dirty build",
            )
    rev = builds[ev.HERE.name]["kernel"]["commit"]
    ev.check(rev == builds[summarize.ATTN.name]["kernel"]["commit"], "Mixed revisions")
    ev.check(set(data["sources"]) == SOURCES, "Missing source")
    for name, digest in data["sources"].items():
        ev.sha(digest)
        if git:
            path = summarize.SOURCES.get(name, ev.HERE) / name
            ev.check(summarize.historical(rev, path) == digest, "Source digest " + name)
    ev.check(
        [(c["offset"], c["length"]) for c in data["cases"]] == list(SLICES),
        "Changed lengths",
    )
    for c in data["cases"]:
        ev.sha(c["prompt"])
        ev.check([v["layer"] for v in c["layers"]] == list(LAYERS), "Changed layers")
        for item in c["layers"]:
            validate_layer(item, c["length"])


def records(data):
    for case in data["cases"]:
        for layer in case["layers"]:
            for test in layer["phases"]:
                prior, rust = (
                    [x for x in test["shots"] if x["method"] == k] for k in METHODS
                )
                old, new = (median(x["ms"] for x in v) for v in (prior, rust))
                yield {
                    "tokens": case["length"],
                    "layer": layer["layer"],
                    "phase": test["phase"],
                    "prior_ms": round(old, 6),
                    "rust_ms": round(new, 6),
                    "ratio": round(old / new, 5),
                    "wins": sum(
                        a["ms"] > b["ms"] for a, b in zip(prior, rust, strict=True)
                    ),
                    "prior_peak": max(s["peak_bytes"] for s in prior),
                    "rust_peak": max(s["peak_bytes"] for s in rust),
                }


def table(data):
    values = list(records(data))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(values[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(values)
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=DST)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = ev.read(a.folder / "front.json")
    validate(data, ev.read(a.records / "lossless-plus.json"), git=a.git)
    path = a.folder / "summary.csv"
    value = table(data)
    if a.write:
        path.write_text(value)
    ev.check(path.read_text() == value, "Stale expert results")
    print("Verified", len(SLICES) * len(LAYERS), "real layer inputs")
