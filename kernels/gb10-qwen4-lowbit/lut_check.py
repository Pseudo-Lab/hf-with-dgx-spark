"""Audit the P4 lookup encoder against all 80 matrices and the non-experts."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import evidence as ev
import micro_check as micro
import retrieval_check

SOURCES = micro.SOURCES | {"lut_run.py", "lut_check.py"}
ORDER = "ABBA"
PANEL = "ABBABAAB"
LAYERS = (0, 13, 26, 39)
EXPERTS = 8


def controls(folder, git):
    ref, _, prior = micro.controls(
        folder / "lowbit", folder / "holdout", folder / "parity-model", git
    )
    control = ev.read(folder / "microscale" / "weights.json")
    micro.weights(control, ref, prior, git)
    return ref, control


def payload(row, mode, control):
    ev.check(
        row["mode"] == mode
        and row["non_expert"] == control["non_expert"]
        and row["model_bytes"] == control["model_bytes"]
        and row["packed"] == [v["packed"] for v in control["matrices"]]
        and type(row["peak"]) is int
        and row["peak"] >= row["model_bytes"]
        and ev.finite(row["seconds"])
        and row["seconds"] > 0,
        "Different P4 conversion, order or timing",
    )


def compare(a, b):
    return {"direct_s": a, "lookup_s": b, "speedup": a / b}


def validate(data, ref, control, git):
    retrieval_check.provenance(data, ref, SOURCES, git, builds=(ev.HERE,))
    rows = data["full"]
    panels = data["panel"]
    ev.check(
        data["control"] == control["verified"]
        and data["order"] == ORDER
        and data["panel_order"] == PANEL
        and len(rows) == len(ORDER)
        and [x["index"] for x in panels]
        == [2 * i + j for i in LAYERS for j in range(2)],
        "Wrong reference or sample schedule",
    )
    for row, mode in zip(rows, ORDER, strict=True):
        payload(row, mode, control)
    medians = []
    for p in panels:
        ev.sha(p["packed"])
        vals = p["samples"]
        ev.check(
            len(vals) == len(PANEL) and all(ev.finite(x) and x > 0 for x in vals),
            "Bad panel clock",
        )
        medians.append(
            compare(
                *(
                    median(v for m, v in zip(PANEL, vals, strict=True) if m == c)
                    for c in "AB"
                )
            )
        )
    result = {
        "values": sum(v["values"] for v in control["matrices"]),
        "model_bytes": control["model_bytes"],
        "panel_values": sum(
            math.prod(micro.SHAPES[p["index"]][1:]) * EXPERTS for p in panels
        ),
        "per_slice": medians,
        "sum_of_medians": compare(
            *(math.fsum(p[k] for p in medians) for k in ("direct_s", "lookup_s"))
        ),
        "full_mean": compare(
            *(
                math.fsum(v["seconds"] for v in rows if v["mode"] == c) / ORDER.count(c)
                for c in "AB"
            )
        ),
        "pairs": [
            compare(rows[0]["seconds"], rows[1]["seconds"]),
            compare(rows[3]["seconds"], rows[2]["seconds"]),
        ],
        "peak_bytes": {
            label: max(v["peak"] for v in rows if v["mode"] == c)
            for c, label in zip("AB", ("direct", "lookup"), strict=True)
        },
    }
    return result


def report(a):
    ref, control = controls(a.inputs, a.git)
    folder = a.inputs / "p4-lut"
    stats = validate(ev.read(folder / "conversion.json"), ref, control, a.git)
    dst = folder / "summary.json"
    raw = (json.dumps(stats, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if a.write:
        dst.write_bytes(raw)
    ev.check(dst.read_bytes() == raw, "Stale conversion summary")
    print("Verified", len(ORDER), "conversions of", stats["values"], "weights")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    report(p.parse_args())
