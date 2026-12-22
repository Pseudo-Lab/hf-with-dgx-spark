"""Check projection layout time and scratch bytes on the exact GPU encoder stream."""

import argparse
import json
import statistics
from pathlib import Path

import evidence as ev
import progressive_check as base
import retrieval_check as provenance

OUT = base.OUT.parent / "prefix-load"
SOURCES = base.SOURCES | {"prefix_load_run.py", "prefix_load_check.py"}
ORDER = "ABBA" + "BAAB"


def stats(row, size, bits):
    ev.check(
        row["bytes"] == size * bits // 8
        and row["book"] == (64 if bits == 2 else 256)
        and row["low"] == row["expected"]
        and row["output"] == row["control"],
        "Changed storage or projection",
    )
    ev.sha(row["low"])
    ev.sha(row["output"])
    ev.check(
        row["order"] == ORDER and len(row["runs"]) == len(ORDER), "Different order"
    )
    groups = {"A": [], "B": []}
    for (duration, inc), arm in zip(row["runs"], ORDER, strict=True):
        ev.check(
            base.positive(duration) and base.positive(inc) and inc >= row["bytes"],
            "Invalid measurement",
        )
        groups[arm].append((duration, inc))
    summary = {}
    for k, v in groups.items():
        summary[k] = {
            "ms": statistics.median(t for t, _ in v) / 1e6,
            "peak_increment": max(h for _, h in v),
        }
    summary["speedup"] = summary["A"]["ms"] / summary["B"]["ms"]
    summary["reduction"] = (
        1 - summary["B"]["peak_increment"] / summary["A"]["peak_increment"]
    )
    return summary


def audit(data, root, git):
    original = ev.read(root / "progressive-gpu/result.json")
    base.audit(original, root, git)
    provenance.provenance(data, original, SOURCES, git, builds=(ev.HERE,))
    ev.check(
        data["previous"] == original["verified"]
        and data["layer"] == base.LAYER
        and data["experts"] == original["experts"]
        and set(data["panels"]) == set(base.SHAPES),
        "Wrong expert panel",
    )
    panels = {}
    for name, (m, k) in base.SHAPES.items():
        item = data["panels"][name]
        ref = original["panels"][name]
        ev.check(
            item["input"] == ref["input"]
            and item["packed"] == ref["packed"]
            and set(item["widths"]) == {"2", "3", "4"}
            and item["shared"] is True
            and item["shared_output"] == item["widths"]["2"]["output"],
            "Changed panel or two-bit view",
        )
        panels[name] = {
            b: stats(x, base.N * m * k, int(b)) for b, x in item["widths"].items()
        }
    return panels


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    d = audit(ev.read(args.folder / "result.json"), args.inputs, args.git)
    path = args.folder / "summary.json"
    text = json.dumps(d, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.write:
        path.write_text(text)
    ev.check(path.read_text() == text, "Changed layout summary")
    print(d)
