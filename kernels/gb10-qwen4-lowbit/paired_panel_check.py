"""Validate the 110 signed projections on their actual full-model activations."""

from statistics import median

import evidence as ev
import tile_profile_check as profile

EXTRA = {"paired_panel_run.py", "paired_panel_check.py"}
OUT = profile.OUT.parent / "paired-panel"
ORDER = "ABBABAAB" * 4
COUNTS = {"qkvz": 30, "query": 10, "output": 40}
ROWS = {"qkvz": 12288, "query": 8192, "output": 2048}


def names(layout, paired, *, mixed=False):
    ev.check(not mixed or paired, "Missing paired projection")
    if mixed:
        return [n.replace("panel_i8_", "panel_i8_mixed_") for n in layout]
    if not paired:
        return layout
    return [n.replace("panel_i8_", "panel_i8_paired_") for n in layout]


def launches(paired, *, mixed=False):
    ev.check(not mixed or paired, "Missing paired projection")
    result = []
    for n in range(40):
        for channels, k in ((8192 if n % 4 == 3 else 12288, 2048), (2048, 4096)):
            warps = (8 if paired else 4) if k == 2048 else 2
            tag = "panel_i8_paired_" if paired else "panel_i8_"
            if mixed:
                warps = 2 if k == 2048 else 1
                tag = "panel_i8_mixed_"
            span = warps * (4 if paired else 2)
            result.append([tag + str(k) + "_32", channels // span, 1, 32 * warps])
    return result


def compare(row, key):
    ev.check(
        row["count"] == COUNTS[key]
        and row["elements"] == 32 * COUNTS[key] * ROWS[key]
        and row["order"] == ORDER
        and len(row["ns"]) == len(ORDER)
        and all(profile.integer(t) for t in row["ns"])
        and set(row["checks"]) == {"A", "B"}
        and row["checks"]["A"] == row["checks"]["B"] == row["expected"]
        and row["linear"] == row["expected"],
        "Changed projection result, timing or layer count",
    )
    ev.sha(row["expected"])
    parts = {
        k: [t / 1e6 for name, t in zip(ORDER, row["ns"], strict=True) if name == k]
        for k in "AB"
    }
    a, b = (median(parts[k]) for k in "AB")
    return {
        "baseline_ms": a,
        "paired_ms": b,
        "speedup": a / b,
        "faster": sum(x > y for x, y in zip(parts["A"], parts["B"], strict=True)),
        "pairs": len(parts["A"]),
    }


def check(sample, baseline):
    first = baseline["samples"][0]
    ev.check(
        first["start"] == 0
        and sample["proof"] == first["serial"]
        and sample["schedule"] == first["schedule"]
        and set(sample["timing"]) == set(COUNTS),
        "Snapshot changed",
    )
    scores = {k: compare(sample["timing"][k], k) for k in COUNTS}
    scores["elements"] = sum(x["elements"] for x in sample["timing"].values())
    return scores
