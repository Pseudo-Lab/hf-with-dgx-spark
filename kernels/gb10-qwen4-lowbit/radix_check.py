"""Audit short Walsh dictionaries at a 2.8-bit expert budget (no text inputs)."""

import argparse
import math
import re
from itertools import combinations
from pathlib import Path

import budgets
import evidence as ev
import mix23_check as mix
import summarize
import walsh_grid_check as grid

OUT = ev.OUT.parent / "radix-fit"
ACTIVE = (64, 76, 84, 90)
SEEDS = ("uniform", "cover", "trim")
SOURCES = (*grid.SOURCES, "radix_fit.py", "radix_check.py")
MASKS = 8


def width(n):
    ev.check(type(n) is int and n in (*ACTIVE, 128), "Bad row count")
    return {64: (4, 24), 76: (4, 25), 84: (5, 32), 90: (4, 26), 128: (4, 28)}[n]


def payload(schedule, gram=2):
    ev.check(len(schedule) == 40, "Expected 40 layers")
    total = 0
    for n in schedule:
        groups, bits = width(n)
        # Per matrix: eight selectors per word, plus one base-n digit.
        # Round tag storage up to multiples of four int32 for alignment.
        for _, m, k in mix.GEOMETRY:
            count = 256 * m * k // 8
            words = (count + groups - 1) // groups
            total += 2 * count + ((words * bits + 127) // 128) * 16
    ref = mix.storage(0, gram)
    size = total + ref["tables"] + ref["fixed"] + ref["ple"]
    return {"codes": total, "bytes": size, "bpw": 8 * size / budgets.PARAMETERS}


def initialize(table, n, method):
    ev.check(n in ACTIVE and method in SEEDS, "Unknown initialization")
    result = [None] * n
    # The low three bits of a mirror-pair index identify the same
    # positional Walsh mask at every width.
    for mask in range(MASKS):
        positions = range(2 * mask, n, 16)
        src = range(2 * mask, 128, 16)
        values = {i: [grid.short.base.as_float(v) for v in table[i]] for i in src}
        dist = {
            (a, b): math.fsum(
                (x - y) ** 2 for x, y in zip(values[a], values[b], strict=True)
            )
            for a in src
            for b in src
        }
        if method == "uniform":
            ranked = sorted(src, key=lambda i: (sum(x * x for x in values[i]), i))
            chosen = tuple(
                ranked[j * 7 // (len(positions) - 1)] for j in range(len(positions))
            )
        else:

            def cost(subset, dist=dist, src=src):
                distances = [min(dist[i, j] for j in subset) for i in src]
                total = math.fsum(distances)
                return (
                    (max(distances), total, subset)
                    if method == "cover"
                    else (total, subset)
                )

            chosen = min(combinations(src, len(positions)), key=cost)
        for dest, original in zip(positions, chosen, strict=True):
            result[dest : dest + 2] = table[original : original + 2]
    return result


def select(trials):
    ev.check(trials.keys() == set(SEEDS), "Missing seed")
    _, label, step = min(
        (r[-1], key, r[0]) for key, v in trials.items() for r in v["trace"]
    )
    return label, step


def reference(inputs, git):
    data = ev.read(inputs / "walsh-grid" / "fit.json")
    grid.audit(data, grid.references(inputs, git=git), git=git)
    return data


def book(ref):
    q = ref["sets"]["2"]
    return q["trials"][q["winner"]]["levels"]


def verify_active(levels, n):
    ev.check(len(levels) == 128 and n in ACTIVE, "Incomplete decoder")
    for i in range(0, 128, 2):
        row = levels[i]
        v = [grid.short.base.as_float(x) for x in row]
        ev.check(
            len(row) == 4
            and sorted(set(v)) == v
            and all(abs(x) <= 8 for x in v)
            and levels[i + 1] == [x ^ 32768 for x in row],
            "Corrupt mirror",
        )
        if i >= n:
            ev.check(row == levels[i % 16], "Inactive tag can win")


def verify(d, ref, git):
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Changed fit",
    )
    ev.check(
        d["model"] == ev.REVISION
        and d["inputs"] == grid.short.base.INPUTS
        and d["action"] == "bounded"
        and d["parent"] == ref["verified"]
        and re.fullmatch("[a-f0-9]{40}", d["revision"])
        and set(d["source"]) == set(SOURCES)
        and set(d["sets"]) == set(map(str, ACTIVE)),
        "Changed source or weights",
    )
    for k, h in d["source"].items():
        ev.sha(h)
        if git:
            ev.check(
                summarize.historical(d["revision"], ev.HERE / k) == h, "Changed encoder"
            )
    parent = ref["sets"]["2"]
    summary = {}
    for n in ACTIVE:
        item = d["sets"][str(n)]
        for key, v in item["trials"].items():
            ev.check(
                v["start"] == ev.fingerprint(initialize(book(ref), n, key)),
                "Wrong masks",
            )
            verify_active(v["levels"], n)
            for (i, a, b), step in zip(v["trace"], grid.short.STEPS, strict=True):
                ev.check(
                    type(i) is int and i == step and 0 < a < 1 and 0 < b < 1,
                    "Different steps",
                )
        ev.check(
            (item["winner"], item["step"]) == select(item["trials"]),
            "Different selection",
        )
        s = summary[str(n)] = {
            "winner": item["winner"],
            "step": item["step"],
            "layout": payload([n] * 40),
        }
        for k in ("third", "last"):
            rows = item[k]["rows"]
            ev.check(
                len(rows) == 80
                and all(0 < r[1] < r[0] and 0 < r[2] < 2 * r[0] for r in rows),
                "Bad panel",
            )
            ev.sha(item[k]["words"])
            hist = item[k]["tags"]
            ev.check(
                len(hist) == n
                and sum(hist) == 819200
                and all(type(v) is int and v >= 0 for v in hist),
                "Wrong tags",
            )
            s[k] = grid.ext.contrast(parent[k]["rows"], rows)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    folder = a.inputs / "radix-fit"
    result = verify(ev.read(folder / "fit.json"), reference(a.inputs, a.git), a.git)
    ev.check(ev.read(folder / "summary.json") == result, "Stale report")
    for n, x in result.items():
        print(n, x["winner"], x["step"], x["last"]["extended"]["relative"])
