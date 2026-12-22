"""Verify the sparse selector experiments and regenerate both timing tables on CPU."""

import argparse
import csv
import io
import re
from pathlib import Path
from statistics import median

import evidence as ev
import head_check
import summarize
import trace_check

SOURCES = head_check.SOURCES | {"qsa_bench.py", "qsa_check.py"}
LENGTHS = (2049, 3969, 4096, 8065, 8192, 16257, 16384, 32641, 32768)
CAPACITIES = (4096, 8192, 16384, 32768)
WIDTHS = tuple(range(1, 9))
METHODS = ("native", "ordered", "membership", "triangle")
PHASES = ("select", "with_masks")
ROUNDS = 8
DST = ev.OUT.parent / "selector"


def order(i):
    p = i % len(METHODS)
    v = METHODS[p:] + METHODS[:p]
    return v[::-1] if i >= len(METHODS) else v


def expectation():
    """Index of the singleton in each induced three-leaf subtree.

    Two opposite FP32 powers larger than 2^24 cancel to zero. A unit
    survives exactly when it joins *after* that cancellation. The eight
    terms in each residue class are folded left to right. Their sixteen
    totals are then folded in order of increasing residue.
    """
    import hashlib
    from itertools import combinations

    winners = bytearray()
    for i, j, k in combinations(range(128), 3):
        a, b, c = i % 16, j % 16, k % 16
        if a == b:
            w = 2
        elif a == c:
            w = 1
        elif b == c:
            w = 0
        else:
            w = (a, b, c).index(max(a, b, c))
        winners.append(w)
    return {
        "queries": len(winners) * 3,
        "columns": [0, 256, 512],
        "sha256": hashlib.sha256(winners).hexdigest(),
    }


def counts(n):
    return {
        "score_count": sum((i + 1) // 4 for i in range(2048, n)),
        "index_bytes": 4 * 2051 * n,
        "packed_bytes": 4 * n * ((n + 127) // 128),
    }


def times(values, r):
    ev.check(
        len(values) == r and all(ev.finite(x) and x > 0 for x in values),
        "Invalid timing samples",
    )


def validate(data, reference, *, git):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Edited measurement",
    )
    trace_check.environment(data, reference)
    ev.check(data["tree"] == expectation(), "Changed reduction order")
    for k in ("kernel", "kernel-builder"):
        meta = data["build"][k]
        ev.check(
            meta["dirty"] is False and re.fullmatch("[a-f0-9]{40}", meta["commit"]),
            "Uncommitted build",
        )
    ev.check(set(data["sources"]) == SOURCES, "Missing source")
    for name, digest in data["sources"].items():
        ev.sha(digest)
        if git:
            p = summarize.SOURCES.get(name, ev.HERE) / name
            ev.check(
                summarize.historical(data["build"]["kernel"]["commit"], p) == digest,
                "Source digest " + name,
            )
    ev.check([c["n"] for c in data["prefill"]] == list(LENGTHS), "Missing prefill")
    for c in data["prefill"]:
        n = c["n"]
        ev.check(
            all(c[k] == v for k, v in counts(n).items()),
            "Incomplete comparisons or byte counts",
        )
        ev.check(
            len(c["masks"]) == (n + 1023) // 1024 and len(c["inputs"]) == 2,
            "Missing mask or Q/K",
        )
        for digest in [c["indices"], c["packed"], *c["inputs"], *c["masks"]]:
            ev.sha(digest)
        ev.check(set(c["times"]) == set(PHASES), "Missing phase")
        for entries in c["times"].values():
            ev.check(set(entries) == set(METHODS), "Missing selector")
            for name, r in entries.items():
                times(r["ms"], ROUNDS)
                size = (
                    "index_bytes" if name in ("native", "ordered") else "packed_bytes"
                )
                ev.check(
                    type(r["peak_bytes"]) is int and r["peak_bytes"] >= c[size],
                    "Invalid peak",
                )
    ev.check(
        [(s["capacity"], s["width"]) for s in data["decode"]]
        == [(cap, d) for cap in CAPACITIES for d in WIDTHS],
        "Missing decode",
    )
    for row in data["decode"]:
        ev.check(
            len(row["output"]) == len(head_check.STARTS)
            and set(row["us"]) == {"triton", "rust"},
            "Missing decode comparison",
        )
        for digest in row["output"]:
            ev.sha(digest)
        for t in row["us"].values():
            times(t, head_check.ROUNDS)


def wins(a, b):
    return sum(x > y for x, y in zip(a, b, strict=True))


def tables(data):
    pre = io.StringIO()
    w = csv.writer(pre, lineterminator="\n")
    w.writerow(
        [
            "tokens",
            "phase",
            "method",
            "median_ms",
            "peak_bytes",
            "bytes_in_selection",
            "native_ratio",
            "ordered_ratio",
            "wins_vs_ordered",
        ]
    )
    for row in data["prefill"]:
        for phase in PHASES:
            variants = row["times"][phase]
            original = variants["native"]["ms"]
            prior = variants["ordered"]["ms"]
            for method in METHODS:
                unit = variants[method]
                t = unit["ms"]
                storage = row[
                    "index_bytes" if method in ("native", "ordered") else "packed_bytes"
                ]
                w.writerow(
                    [
                        row["n"],
                        phase,
                        method,
                        round(median(t), 6),
                        unit["peak_bytes"],
                        storage,
                        round(median(original) / median(t), 5),
                        round(median(prior) / median(t), 5),
                        wins(prior, t),
                    ]
                )
    dec = io.StringIO()
    w = csv.writer(dec, lineterminator="\n")
    w.writerow(["capacity", "width", "triton_us", "rust_us", "triton_ratio", "wins"])
    for row in data["decode"]:
        a, b = (row["us"][k] for k in ("triton", "rust"))
        w.writerow(
            [
                row["capacity"],
                row["width"],
                round(median(a), 4),
                round(median(b), 4),
                round(median(a) / median(b), 5),
                wins(a, b),
            ]
        )
    return {"prefill.csv": pre.getvalue(), "decode.csv": dec.getvalue()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=DST)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    d = ev.read(args.folder / "selector.json")
    validate(d, ev.read(args.records / "reference.json"), git=args.git)
    for name, contents in tables(d).items():
        path = args.folder / name
        if args.write:
            path.write_text(contents)
        ev.check(path.read_text() == contents, "Stale QSA results")
    print(
        "Checked", len(d["prefill"]), "prefixes and", len(d["decode"]), "decode cases"
    )
