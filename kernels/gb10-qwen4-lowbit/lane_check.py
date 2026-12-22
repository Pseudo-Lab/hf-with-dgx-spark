"""Verify the paired, same-weight projection timing experiment offline."""

import argparse
import csv
import io
import re
from itertools import permutations
from pathlib import Path
from statistics import median

import evidence as ev
import summarize
import trace_check

SHAPES = {
    "in_proj_qkv": (8192, 2048),
    "in_proj_z": (4096, 2048),
    "out_proj": (2048, 4096),
}
LAYERS = (0, 1, 6, 10, 17, 22, 30, 37)
WIDTHS = tuple(range(1, 17))
BITS = (12, 8, 4)
PATHS = ("scalar", "prior", "candidate")
GROUPED = ("prior", "single", "candidate")
ORDERS = tuple(permutations(GROUPED))
ROUNDS = 12
REPEATS = 4
SOURCES = {
    "lane_bench.py",
    "lane_check.py",
    "accuracy.py",
    "benchmark_model.py",
    "experiment.py",
    "record.py",
    "study.py",
    "evidence.py",
    "summarize.py",
    "trace_check.py",
    "quality.py",
}
OUT = ev.OUT.parent / "projection"


def impl(bits, k, d, *, grouped_rows=None):
    # Independent copy of the launch policy for auditing the device log.
    first = 4 if k == 4096 and bits != 4 else 6
    if d < first:
        return "prior"
    width = next(n for n in (4, 6, 8, 10, 12, 16) if n >= d)
    symbol = f"project{bits}_k{k}_d{width}"
    if bits == 4 and grouped_rows:
        if width == 8 or (k == 2048 and width == 10):
            return symbol + "x2"
        if k == 2048 and (width in (12, 16) or (width == 6 and grouped_rows == 8192)):
            return symbol + "x4"
    return symbol


def rows(group, grouped=False):
    paths = GROUPED if grouped else PATHS
    name = group["name"]
    m, k = SHAPES[name]
    n = len(LAYERS)
    bits = group["bits"]
    ev.check(type(bits) is int and bits in BITS, "Unexpected precision")
    count = n * m * k
    if bits == 12:
        extra = group["bytes"] - count * 49 // 32
        ev.check(
            type(extra) is int and 0 <= extra <= count and extra % 128 == 0,
            "Wrong side table",
        )
    else:
        expected = count * 65 // 64 if bits == 8 else count * 5 // 8 + count // 2048 * 2
        ev.check(
            type(group["bytes"]) is int and group["bytes"] == expected,
            "Wrong quantized bytes",
        )
    ev.check(
        len(group["source"]) == len(set(group["source"])) == n,
        "Repeated or missing layer",
    )
    if bits == 12:
        ev.check(
            group["restored"] == ev.fingerprint(group["source"]),
            "Changed lossless weights",
        )
    for sha in [group["restored"], *group["source"]]:
        ev.sha(sha)
    ev.check(
        [v["width"] for v in group["cases"]] == list(WIDTHS), "Missing projection width"
    )
    table = []
    for v in group["cases"]:
        d = v["width"]
        ev.check(
            type(d) is int
            and v["kernel"] == impl(bits, k, d, grouped_rows=m if grouped else None),
            "Unexpected dispatch",
        )
        ev.sha(v["input"])
        ev.sha(v["control"])
        ev.check(set(v["runs"]) == set(paths), "Missing comparison")
        for s in v["runs"].values():
            ev.check(s["output"] == v["control"], "Different projection")
            ev.check(
                len(s["ms"]) == ROUNDS and all(ev.finite(t) and t > 0 for t in s["ms"]),
                "Invalid times",
            )
        first, a, b = (v["runs"][key]["ms"] for key in paths)
        ratios = [x / y for x, y in zip(a, b, strict=True)]
        scale = 1000 / (REPEATS * n)
        table.append(
            [
                name,
                bits,
                d,
                v["kernel"],
                n * m * d,
                round(median(first) * scale, 4),
                round(median(a) * scale, 4),
                round(median(b) * scale, 4),
                round(median(ratios), 5),
                round(min(ratios), 5),
                round(max(ratios), 5),
                sum(q > 1 for q in ratios),
            ]
        )
    return table


def report(doc, reference, git):
    ev.check(
        doc["verified"]
        == ev.fingerprint({k: v for k, v in doc.items() if k != "verified"}),
        "Edited record",
    )
    trace_check.environment(doc, reference)
    ev.check(
        doc["layers"] == list(LAYERS)
        and doc["rounds"] == ROUNDS
        and doc["repeats"] == REPEATS,
        "Changed schedule",
    )
    ev.check(set(doc["sources"]) == SOURCES, "Missing code")
    for field in ("kernel", "kernel-builder"):
        v = doc["build"][field]
        ev.check(
            v["dirty"] is False and re.fullmatch("[0-9a-f]{40}", v["commit"]),
            "Unpinned kernel",
        )
    commit = doc["build"]["kernel"]["commit"]
    for file, sha in doc["sources"].items():
        ev.sha(sha)
        if git:
            ev.check(
                sha
                == summarize.historical(
                    commit, summarize.SOURCES.get(file, ev.HERE) / file
                ),
                "Changed source " + file,
            )
    ev.check(
        [(g["bits"], g["name"]) for g in doc["groups"]]
        == [(b, k) for b in BITS for k in SHAPES],
        "Missing group",
    )
    mode = doc.get("schedule", "positions")
    ev.check(mode in ("positions", "channels"), "Unexpected schedule")
    grouped = mode == "channels"
    matched = {}
    for group in doc["groups"]:
        key = group["name"]
        identity = (group["source"], [case["input"] for case in group["cases"]])
        ev.check(
            matched.setdefault(key, identity) == identity, "Unmatched weights or inputs"
        )
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(
        [
            "projection",
            "weight_bits",
            "width",
            "kernel",
            "elements",
            *[name + "_us" for name in (GROUPED if grouped else PATHS)],
            "paired_median",
            "paired_min",
            "paired_max",
            "wins",
        ]
    )
    for g in doc["groups"]:
        out.writerows(rows(g, grouped))
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    args = p.parse_args()
    data = report(
        ev.read(args.folder / "rows.json"),
        ev.read(args.records / "reference.json"),
        args.git,
    )
    path = args.folder / "summary.csv"
    if args.write:
        path.write_text(data)
    ev.check(path.read_text() == data, "Stale projection table")
    print(data, end="")
