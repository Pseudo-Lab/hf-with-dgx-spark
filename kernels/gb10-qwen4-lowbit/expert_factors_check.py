"""Validate calibration-free W3 factor provenance, sizes and witness values offline."""

import argparse
import re
from pathlib import Path

import expert_moments_check as parent
from expert_moments_check import ev, summarize

OUT = ev.OUT.parent / "expert-factors"
MODES = ("joint", "joint_power")
SIZES = {"column": 512, "joint": 8192, "joint_power": 8192}
SOURCES = (*parent.SOURCES, "expert_factors_run.py")


def verify(d):
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Different factors",
    )
    return d["verified"]


def controls(inputs, git):
    sample = ev.read(inputs / "expert-moments" / "sample.json")
    parent.report(sample, git)
    ctrl = ev.read(inputs / "h16-allocation" / "weights.json")
    ev.check(
        verify(ctrl)
        == "dce990112705ba619b5ba19ef7204693907fc108ec71ad7b095c9d1e42cbafc5"
        and sample["verified"]
        == "5bcbbe439751a0960368f08cc174b19c73b769b0d598c6a5dcbc8d02ea22d750",
        "Different conversion or CPU witnesses",
    )
    return ctrl, sample


def layer(row, i, ctrl, witness):
    ev.check(
        row["layer"] == i
        and row["expert"] == witness["expert"]
        and row["weights"] == ctrl["weights"]
        and row["gain"] == witness["gain"],
        "Different expert or weights",
    )
    ev.sha(row["file"])
    values = row["values"]
    ev.check(
        set(values) == set(SIZES)
        and values["joint"]["input"] == values["joint_power"]["input"],
        "Missing or different starting scale",
    )
    for key, size in SIZES.items():
        v = values[key]
        mode = "joint" if key == "column" else key
        field = "column" if key == "column" else "scale"
        target = witness["cases"][mode]
        ev.sha(v["input"])
        ev.sha(v["output"])
        ev.check(
            v["sample"] == target[field]
            and v["input"] != v["output"]
            and type(v["changed"]) is int
            and target[field + "_changes"]
            <= v["changed"]
            <= size * 255 + target[field + "_changes"],
            "Bad sample or change count",
        )
    ev.check(
        len({v["output"] for v in values.values()}) == len(values), "Duplicated variant"
    )


def report(d, inputs, git):
    ctrl, sample = controls(inputs, git)
    verify(d)
    ev.check(
        d["cache"] == sample["cache"]
        and d["parent"] == sample["verified"]
        and d["control"] == ctrl["verified"]
        and d["revision"] == ev.REVISION
        and d["torch"] == sample["torch"]
        and re.fullmatch("[0-9a-f]{40}", d["commit"])
        and set(d["source"]) == set(SOURCES),
        "Wrong conversion",
    )
    for name, val in d["source"].items():
        ev.sha(val)
        if name in sample["source"]:
            ev.check(val == sample["source"][name], "Changed fitting algorithm")
        if git:
            ev.check(
                summarize.historical(d["commit"], ev.HERE / name) == val, "Wrong source"
            )
    rows = d["rows"]
    ev.check(
        len(rows) == 40 and len({row["file"] for row in rows}) == 40, "Missing layer"
    )
    for i, r in enumerate(rows):
        layer(r, i, ctrl["rows"][i], sample["rows"][i])
    count = 40 * 256
    changed = {k: sum(row["values"][k]["changed"] for row in rows) for k in SIZES}
    return {
        "experts": count,
        "bytes_per_variant": 2 * count * parent.SIZE,
        "words": {k: size * count for k, size in SIZES.items()},
        "changed": changed,
    }


def read(inputs, git):
    d = ev.read(inputs / "expert-factors" / "factors.json")
    report(d, inputs, git)
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    base = a.inputs / "expert-factors"
    summary = report(ev.read(base / "factors.json"), a.inputs, a.git)
    dest = base / "summary.json"
    if a.write:
        import json

        with dest.open("x") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
            f.write("\n")
    ev.check(ev.read(dest) == summary, "Output accounting")
    print(summary)
