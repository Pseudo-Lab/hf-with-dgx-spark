"""Audit fresh CLI processes and every verified prefix of all six wide graphs."""

import argparse
import json
from pathlib import Path

import spark_profile_check as control
from spark_profile_check import ev

FOLDER = ev.OUT.parent / "spark-startup"
SOURCES = control.SOURCES | {"spark_startup_run.py", "spark_startup_check.py"}
WIDTHS = (32, 32, 64, 64, 128, 128)
ORDER = (False, True, True, False)


def details(measure, j):
    reuse = ORDER[j]
    ev.check(
        type(measure["index"]) is int
        and measure["index"] == j
        and measure["reuse"] is reuse
        and type(measure["elapsed_ns"]) is int
        and measure["elapsed_ns"] > 0
        and len(measure["graphs"]) == len(WIDTHS),
        "Invalid CLI trial",
    )
    wide = 0
    calls = 0
    memory = []
    for n, row in zip(WIDTHS, measure["graphs"], strict=True):
        ev.check(
            all(type(v) is int for v in row.values())
            and row["width"] == row["commits"] == row["reference_steps"] == n
            and row["prefix_sum"] == n * (n + 1) // 2
            and row["forwards"] == (3 if reuse else n)
            and 0 < row["time_ns"] < measure["elapsed_ns"],
            "Incomplete wide graph test",
        )
        size = row["snapshot_bytes"]
        ev.check(
            (n * ev.V * 2 < size < 256 * 2**20) if reuse else size == 0,
            "Unexpected snapshot footprint",
        )
        wide += row["time_ns"]
        calls += row["forwards"]
        memory.append(size)
    ev.check(
        memory[::2] == memory[1::2] and wide < measure["elapsed_ns"],
        "Inconsistent graph timings",
    )
    return {
        "wide_ns": wide,
        "calls": calls,
        "max_snapshot": max(memory),
        "elapsed_ns": measure["elapsed_ns"],
    }


def compare(data):
    trials = [details(d["startup"], i) for i, d in enumerate(data)]
    ev.check(
        len(trials) == 4
        and all(
            t["elapsed_ns"] - t["wide_ns"] > d["total_seconds"] * 1e9
            for t, d in zip(trials, data, strict=True)
        ),
        "Impossible timers",
    )
    out = {}
    for name, use in (("standard", False), ("reuse", True)):
        rows = [t for t, y in zip(trials, ORDER, strict=True) if y == use]
        out[name] = {
            "commits": sum(WIDTHS),
            "forwards": rows[0]["calls"],
            "snapshot_bytes": max(r["max_snapshot"] for r in rows),
        }
        for k in ("wide", "elapsed"):
            out[name][k] = [v[k + "_ns"] / 1e9 for v in rows]
    for key in ("wide", "elapsed"):
        a = out["standard"][key]
        b = out["reuse"][key]
        out[key] = {
            "speedup": sum(a) / sum(b),
            "saved_seconds": (sum(a) - sum(b)) / 2,
            "ratios": [x / y for x, y in zip(a, b, strict=True)],
        }
    return out


def verify(folder, inputs, git):
    result = {}
    anchor = None
    for mode in control.PINNED:
        rows = []
        for j in range(len(ORDER)):
            d = ev.read(folder / f"{mode}-{j}.json")
            control.audit(d, inputs, mode, git, sources=SOURCES)
            if anchor is None:
                anchor = d
            ev.check(
                d["build"] == anchor["build"] and d["sources"] == anchor["sources"],
                "Inconsistent startup versions",
            )
            rows.append(d)
        result[mode] = compare(rows)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    report = verify(a.folder, a.inputs, a.git)
    path = a.folder / "summary.json"
    if a.write:
        with path.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    ev.check(ev.read(path) == report, "Changed startup comparison")
    print(report)
