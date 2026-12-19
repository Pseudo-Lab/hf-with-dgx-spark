"""Check finite column products, all routed experts and exact W3 queue replay."""

import argparse
import json
import re
from pathlib import Path

import evidence as ev
import predicated_check as base
import state_vector_check as state
import vocab32_check as wide32

OUT = wide32.OUT.parent / "column-tiles"
ORDER = ("vector", "column")
TRIALS = ORDER + ORDER[::-1]
SIDES = ("up", "down")
SOURCES = (
    base.SOURCES | state.SOURCES | {"column_tiles_run.py", "column_tiles_check.py"}
)
LABELS = "0f5d85b5b2d9cff69fa712366382785e9f2628cc566df072a351614e7d887c03"
BYTES = 40 * 256 * (2048 + 512) * 2
options = base.options
inputs = base.inputs


def distribution(trace):
    ev.check(
        trace["sha256"] == LABELS and trace["live"] == 511 * 40,
        "Different routing choices",
    )
    table = trace["histograms"]
    ev.check(len(table) == 511, "Missing router result")
    for row in table:
        ev.check(
            len(row) == 33
            and all(type(x) is int and x >= 0 for x in row)
            and sum(row) == 40 * 256
            and sum(i * n for i, n in enumerate(row)) == 40 * 32 * 8,
            "Invalid expert population",
        )

    def span(start, count):
        h = [sum(q) for q in zip(*table[start : start + count], strict=True)]
        live = sum(h[1:])
        # At most one 32-slot job per active expert per layer.
        # Count unique W3 symbols and one FP16 scale per group of 128.
        # Not hardware DRAM transactions or total bytes including all operands.
        values = live * (1024 * 2048 + 2048 * 512)
        return {
            "count": count,
            "histogram": h,
            "mean_jobs": live / count,
            "unique_weight_bytes": values * 3 // 8 + values // 128 * 2,
            "three_fragments": sum(h[17:25]),
            "four_fragments": sum(h[25:]),
        }

    return {str(i): span(i, n) for i, n in ((0, 511), (8, 8), (248, 8), (496, 8))}


def projection(measures, *, order=ORDER):
    ev.check(set(measures) == set(SIDES), "Expected up and down")
    result = {}
    for side in SIDES:
        z = measures[side]
        ev.check(
            set(z["outputs"]) == set(order)
            and re.fullmatch("[a-f0-9]{64}", z["expected"])
            and all(v == z["expected"] for v in z["outputs"].values()),
            "Projection changed",
        )
        times = {k: [] for k in order}
        for idx, trial in enumerate(z["trials"]):
            ev.check(
                [p[0] for p in trial] == list(order[:: 1 if idx % 2 == 0 else -1]),
                "Wrong measurement order",
            )
            for k, ns in trial:
                ev.check(wide32.positive(ns), "Timing missing")
                times[k].append(ns)
        a, b = times.values()
        ev.check(len(a) == len(b) == 16, "Incomplete snapshot")
        pairs = [sum(a[j : j + 2]) / sum(b[j : j + 2]) for j in range(0, len(a), 2)]
        result[side] = {
            "ms": [sum(t) / 16e6 for t in (a, b)],
            "speedup": sum(a) / sum(b),
            "pairs": pairs,
            "wins": sum(v > 1 for v in pairs),
        }
    return result


def audit(d, source, git):
    gold = base.target(d, source, git, SOURCES, ORDER)
    for tag in ORDER:
        row = d["arms"][tag]
        column = tag == "column"
        wide32.arm(
            row, wide32.settings("p8-wide"), vector=True, tiles=True, column=column
        )
        ev.check(
            row["column_bytes"] == (BYTES if column else 0), "Private column allocation"
        )
        state.validate_gather(row["gather_grid"], True)
        state.modes("vector", row["steps"])
        wide32.proof(gold, row["proof"])
    for v in d["runs"]:
        wide32.timing(gold, v)
    result = base.summary(d["runs"], order=ORDER)
    for tag in ORDER:
        spans = []
        for trial in d["runs"]:
            if trial["layout"] == tag:
                times = [(e["first_ns"], e["last_ns"]) for e in trial["events"]]
                ev.check(
                    len(times) == 32 and len(set(times)) == 1,
                    "Different token timelines",
                )
                a, b = times[0]
                ev.check(0 < a < b <= trial["ns"], "Negative decode interval")
                spans.append(b - a)
        result[tag]["decode_tps"] = 2 * 32 * 511 * 1e9 / sum(spans)
    result["projection"] = projection(d["projection"])
    result["routes"] = distribution(d["routes"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    s = audit(ev.read(a.folder / "result.json"), inputs(a), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(s, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == s, "Stale W3 routing evidence")
    print("32-slot W3 rate", [s[k]["tps"] for k in ORDER])


if __name__ == "__main__":
    main()
