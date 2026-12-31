"""Bind two-bank GPU traces to every verified stream of the weight-only fit."""

import argparse
from pathlib import Path

import dual_grid_check as dual
import evidence as ev
import stripe_kernel_check as core

OUT = ev.OUT.parent / "dual-kernel"
PROFILE = core.Profile(
    "dual",
    42 * 16,
    "902c3bfc03b2c7f5d5fb15c6ac387032f0f681c3f95cddb3f8ec418cedcb6d3e",
    core.SOURCES | dual.SOURCES | {"dual_kernel_check.py", "dual_kernel_run.py"},
    ["stripe", "tied", "dual", "dual", "tied", "stripe"],
    {k.replace("stripe84", "dual84"): v for k, v in core.HITS.items()},
)


def layout(data):
    ev.check(
        data["winner"] == "walsh-half"
        and data["sign"] == dual.WALSH
        and data["bank"] == [240] * 42,
        "Kernel requires Walsh signs and the fixed 4+4 split",
    )


def inputs(folder, git):
    d, _ = dual.verify(folder / "dual-grid", folder, git)
    layout(d)
    return d, {"levels": d["levels"]}


def verify(folder, root, git):
    raw = ev.read(folder / "measure.json")
    result = core.audit(raw, inputs(root, git)[0], git, PROFILE)
    ev.check(result == ev.read(folder / "summary.json"), "Changed dual kernel result")
    return raw, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    print(verify(a.folder, a.inputs, a.git)[1])
