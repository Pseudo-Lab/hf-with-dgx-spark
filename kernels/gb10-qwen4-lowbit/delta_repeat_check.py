"""Verify the independent BF16 rerun and pool both trials without exclusions."""

import argparse
import json
import statistics
from pathlib import Path

import delta_scan_check as scan
import evidence as ev

OUT = scan.OUT.parent / "delta-repeat"


def pool(first, second):
    combined = {}
    for metric in ("first_ms", "wall_ms"):
        a, b = [sum(d[metric]["sums"][i] for d in (first, second)) for i in range(2)]
        combined[metric] = {
            "sums": [a, b],
            "ratio": a / b,
            "wins": first[metric]["wins"] + second[metric]["wins"],
        }
    return combined


def stability(item):
    rows = item["cases"]["8192"]["runs"]
    first = [r["first_ns"] for r in rows]
    worst = first.index(max(first))
    return {
        "slowest_ordinal": worst + 1,
        "arm": rows[worst]["arm"],
        "slowest_ns": first[worst],
        "peaks_bytes": sorted({r["peak"] for r in rows}),
        "medians_ms": {
            arm: statistics.median(r["first_ns"] / 1e6 for r in rows if r["arm"] == arm)
            for arm in "AB"
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    scan.COMMON.q.args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--scan", type=Path, default=scan.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    profile = "lossless-plus"
    refs = scan.COMMON.references(a, profile)
    original = ev.read(a.scan / "reference.json")
    scan.audit(original, refs, "reference", a.git)
    files = [ev.read(folder / (profile + ".json")) for folder in (a.scan, a.folder)]
    for sample in files:
        scan.compare(sample, original)
    initial, repeat = [scan.audit(sample, refs, profile, a.git) for sample in files]
    ev.check(
        files[0]["sources"] == files[1]["sources"]
        and files[0]["build"] == files[1]["build"],
        "Changed sources or packages",
    )
    for key in scan.INPUTS:
        x, y = [run["cases"][key]["runs"] for run in files]
        ev.check(
            all(
                (r["first_ns"], r["total_ns"]) != (s["first_ns"], s["total_ns"])
                for r, s in zip(x, y, strict=True)
            ),
            "Duplicated timing pair",
        )
    ev.check(
        initial == ev.read(a.scan / "summary.json")[profile], "Changed primary result"
    )
    summary = {
        "initial": ev.fingerprint(files[0]),
        "diagnostics_8192": [stability(v) for v in files],
        "repeat": repeat,
        "combined": pool(initial, repeat),
    }
    print("repeat", repeat["first_ms"], repeat["wall_ms"])
    print("combined", summary["combined"])
    raw = json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path = a.folder / "pooled.json"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Stale repeated BF16 totals")


if __name__ == "__main__":
    main()
