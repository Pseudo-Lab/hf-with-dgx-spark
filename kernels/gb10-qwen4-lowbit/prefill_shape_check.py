"""Audit the row-count-dependent reduction of Qwen 4 prefill projections."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import gpuwerk32_check as wide
import retrieval_check

OUT = wide.OUT.parent / "prefill-shape"
SOURCES = {
    "prefill_shape_run.py",
    "prefill_shape_check.py",
    "torch-ext/gb10_qwen4_lowbit/prefill_cut.py",
    "vocab_extent.py",
}
SHAPES = {
    "qkv": (2048, 8192),
    "z": (2048, 4096),
    "out": (4096, 2048),
    "mix": (8192, 256),
    "gate": (2048, 32),
    "inject": (8192, 4),
}
INTERVALS = {"qkv": [], "z": [[17, 32]], "out": [[17, 96]]}
CUTS = {512: (33, 64), 832: (65, 96)}
PACKS = [list(range(start, start + 16)) for start in range(33, 129, 16)] + [
    [33, 128, 97, 64, 96, 65, 62, 75, 101, 93, 40, 85, 112, 67, 96, 63]
]
ORDER = ["one", "packed", "packed", "one"] * 4
STEPS = 8


def ranges(a):
    spans = []
    for n, v in enumerate(a, start=13):
        if v:
            if spans and spans[-1][1] + 1 == n:
                spans[-1][1] = n
            else:
                spans.append([n, n])
    return spans


def lengths(prior):
    ev.check(
        prior["verified"]
        == ev.fingerprint({k: v for k, v in prior.items() if k != "verified"}),
        "Bad source",
    )
    seq = [v["length"] for v in prior["inputs"]]
    ev.check(
        len(seq) == 128 and all(type(t) is int and 65 <= t <= 128 for t in seq),
        "Changed prompt lengths",
    )
    return seq


def matrix(row, name, stress):
    k, n = SHAPES[name]
    ev.check(
        row["name"] == name
        and row["stress"] is stress
        and row["shape"] == [k, n]
        and row["seed"] == 1263290 + n + int(stress)
        and row["finite"] is True,
        "Wrong geometry or non-finite input",
    )
    for key in ("x", "weight", "whole"):
        ev.sha(row[key])
    changes = row["changed"]
    ev.check(
        len(changes) == 2036
        and all(type(v) is int and 0 <= v <= i * n for i, v in enumerate(changes, 13))
        and changes[-1] == 0,
        "Invalid BF16 mismatch count",
    )
    bins = ranges(changes)
    if name in INTERVALS:
        ev.check(bins == INTERVALS[name], "Projection boundary moved")
    else:
        ev.check(
            any(changes[65 - 13 : 129 - 13]),
            "Expected a counterexample in the prefill bucket",
        )
    if name == "out":
        for item, (span, (a, b)) in zip(row["cut"], CUTS.items(), strict=True):
            ev.sha(item["sha"])
            ev.check(
                item["span"] == span
                and item["sha"] == item["serial"]
                and len(item["counts"]) == b - a + 1
                and all(type(v) is int and v == 0 for v in item["counts"]),
                "Split no longer reproduces the original linear",
            )
        ev.check(len(row["packs"]) == len(PACKS), "Incomplete row groups")
        for ns, s in zip(PACKS, row["packs"], strict=True):
            ev.sha(s["one"])
            ev.check(
                s["lengths"] == ns
                and s["one"] == s["packed"]
                and (s["joint"] != s["one"]) == (min(ns) <= 96),
                "Different packed result or invalid negative control",
            )
            ev.sha(s["joint"])
    else:
        ev.check("cut" not in row and "packs" not in row, "Misplaced output test")
    return {
        "changes": sum(changes),
        "different_sizes": sum(v > 0 for v in changes),
        "intervals": bins,
        "different_65_128": sum(v > 0 for v in changes[65 - 13 : 129 - 13]),
    }


def times(item, ns):
    ev.check(item["lengths"] == ns and item["steps"] == STEPS, "Wrong work")
    ev.sha(item["one"])
    ev.sha(item["joint"])
    ev.check(item["one"] == item["packed"] != item["joint"], "Changed row bits")
    for tag, trial in zip(ORDER, item["trials"], strict=True):
        ev.check(
            trial["op"] == tag and type(trial["ns"]) is int and trial["ns"] > 0,
            "Wrong crossover order",
        )
    totals = {
        tag: median([r["ns"] for r in item["trials"] if r["op"] == tag])
        / (1000 * STEPS)
        for tag in ("one", "packed")
    }
    chunks = item["trials"]
    pairs = [
        chunks[j + i]["ns"] / chunks[j + h]["ns"]
        for j in range(0, len(ORDER), 4)
        for i, h in ((0, 1), (3, 2))
    ]
    return dict(
        totals,
        ratio=totals["one"] / totals["packed"],
        wins=sum(x > 1 for x in pairs),
        pairs=len(pairs),
    )


def audit(data, prior, git):
    retrieval_check.provenance(data, prior, SOURCES, git, builds=(ev.HERE,))
    seq = lengths(prior)
    ev.check(data["parent"] == prior["verified"], "Unpaired measurements")
    results = {}
    for case, group in zip((False, True), data["runs"], strict=True):
        results["stress" if case else "standard"] = {
            name: matrix(row, name, case)
            for name, row in zip(SHAPES, group, strict=True)
        }
    results["times"] = [
        times(v, seq[:n]) for n, v in zip((8, 16), data["times"], strict=True)
    ]
    ev.check(
        type(data["peak"]) is int and 0 < data["peak"] < 2**31,
        "Excess temporary memory",
    )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--wide", type=Path, default=wide.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    res = audit(ev.read(a.folder / "result.json"), ev.read(a.wide / "w3.json"), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
    ev.check(res == ev.read(path), "Stale dispatch summary")
    print(res)


if __name__ == "__main__":
    main()
