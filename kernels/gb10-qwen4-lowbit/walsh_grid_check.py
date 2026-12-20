"""Audit the initial mask/scale experiment and the independent CUDA replay."""

import argparse
import re
from pathlib import Path

import evidence as ev
import extend_fit_check as ext
import summarize
import walsh_fit_check as short

LABELS = ("none", "quarter", "full")
SOURCES = (*short.SOURCES, "walsh_grid.py", "lane_model_run.py")
KERNEL = "3bf981fa662668e7acd5b0945170402cc561b9a3"
GEOMETRY = {"gate_up": (1024, 2048), "down": (2048, 512)}
PINS = {
    "2": "465d17ca447e9a2ddddc929c2c81488e8b9e166e2e682861e742399ad2b2b73a",
    "3": "7470862528f21a17b6e25d7575999c326769be3ef1dcf746bd6d7f8fcefd2c91",
}


def select(trials):
    ev.check(trials.keys() == set(LABELS), "Missing candidate")
    _, label, step = min(
        (r[-1], key, r[0]) for key, y in trials.items() for r in y["trace"]
    )
    return label, step


def references(inputs, *, git):
    orig = ev.read(inputs / "lane-fit/result.json")
    baseline = ev.read(inputs / "sign128-fit/fit.json")
    prior = ev.read(inputs / "extended-fit/fit.json")
    ext.audit(prior, orig, baseline, git=git)
    return orig, baseline, prior


def common(d, action, pin, *, git):
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Changed record",
    )
    ev.check(
        d["action"] == action
        and d["model"] == ev.REVISION
        and d["inputs"] == short.base.INPUTS
        and d["parent"] == pin
        and d["sets"].keys() == PINS.keys(),
        "Different run",
    )
    ev.check(
        set(d["source"]) == set(SOURCES)
        and re.fullmatch("[0-9a-f]{40}", d["revision"]),
        "Missing source",
    )
    for name, h in d["source"].items():
        ev.sha(h)
        if git:
            ev.check(
                h == summarize.historical(d["revision"], ev.HERE / name),
                "Different driver",
            )


def case(b, item, old):
    for trial in item["trials"].values():
        grid = trial["levels"]
        ev.check(len(grid) == 128, "Bad table count")
        for row, mirror in zip(grid[::2], grid[1::2], strict=True):
            vals = [short.base.as_float(t) for t in row]
            ev.check(
                len(row) == 1 << int(b)
                and vals == sorted(set(vals))
                and mirror == [v ^ 32768 for v in row],
                "Invalid mirror",
            )
        trace = trial["trace"]
        ev.check(
            len(trace) == len(short.STEPS)
            and all(
                type(i) is int and i == j and 0 < a < 1 and 0 < v < 1
                for (i, a, v), j in zip(trace, short.STEPS, strict=True)
            ),
            "Missing fit step",
        )
    ev.check(
        (item["winner"], item["step"]) == select(item["trials"]), "Unexpected selection"
    )
    out = {"winner": item["winner"], "step": item["step"]}
    for k, panel in (("third", "third"), ("last", "rows")):
        ev.check(len(item[k]["rows"]) == 80, "Missing weights")
        out[k] = ext.contrast(old[panel], item[k]["rows"])
    ev.check(ev.fingerprint(item) == PINS[b], "Changed CPU fit")
    return out


def audit(d, refs, *, git):
    prior = refs[-1]
    common(d, "fit", prior["verified"], git=git)
    return {
        b: case(b, item, prior["sets"]["walsh128" + b]) for b, item in d["sets"].items()
    }


def projections(proof, b):
    ev.check(proof.keys() == GEOMETRY.keys(), "Missing shape")
    for op, (m, k) in GEOMETRY.items():
        rec = proof[op]
        ev.sha(rec["words"])
        ev.sha(rec["reference"])
        ev.check(
            rec["elements"] == 16 * m
            and set(rec["paths"]) == {"compact", "padded", "stream"},
            "Missing comparison",
        )
        for name, test in rec["paths"].items():
            width = 32 if name == "padded" else 8 * int(b) + 7
            ev.check(
                test["result"] == rec["reference"]
                and test["bytes"] == m * k * width // 8
                and test["table"] == 2048,
                "Different BF16 result or size",
            )
            ev.sha(test["packed"])
        ev.check(
            rec["paths"]["compact"] == rec["paths"]["stream"], "Different stream layout"
        )


def gpu(d, fit, *, git):
    common(d, "gpu", fit["verified"], git=git)
    ev.check(
        d["device"] == "NVIDIA GB10"
        and d["build"]["kernel"]["commit"] == KERNEL
        and d["source"] == fit["source"],
        "Different device or implementation",
    )
    for b, panels in d["sets"].items():
        ev.check(set(panels) == {"third", "last"}, "Missing evaluation panel")
        for k, row in panels.items():
            ev.check(
                row["words"] == fit["sets"][b][k]["words"]
                and row["elements"] == 819200,
                "Different GPU assignment",
            )
            projections(row["projection"], b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    folder = a.inputs / "walsh-grid"
    d = ev.read(folder / "fit.json")
    stats = audit(d, references(a.inputs, git=a.git), git=a.git)
    ev.check(stats == ev.read(folder / "summary.json"), "Changed table")
    gpu(ev.read(folder / "gpu.json"), d, git=a.git)
    print("checked 6 initializations, 4 CUDA assignments and 24 projections")
