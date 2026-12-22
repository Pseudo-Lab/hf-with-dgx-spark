"""Check the pre- and post-exchange GB10 attention kernels on identical grids."""

import argparse
import json
from pathlib import Path

import evidence as ev
import mixed_panel_check as panel
import predicated_check as base
import state_vector_check as state
import vocab32_check as wide32

OUT = wide32.OUT.parent / "panel-exchange"
ORDER = ("leader", "exchange")
TRIALS = ORDER + ORDER[::-1]
SOURCES = panel.SOURCES | {"panel_exchange_run.py", "panel_exchange_check.py"}
options = base.options
inputs = base.inputs
PREVIOUS = "f3e89faa46a6d71cf6a78d3bc356671ad7d772c5"
BEFORE = "071bd02e60ff4f6f2e1fba01419686f3b986515d302f792c190ebd361b05878a"
AFTER = "f60d35638e442c4216ddd6e1a14cd6a08abfd0d0dedd5178af1f78c6b7e78d9d"


def identities(d, git):
    base.identities(d, git, revision=PREVIOUS, before=BEFORE, after=AFTER, order=ORDER)


def audit(d, source, git):
    rows = base.target(d, source, git, SOURCES, ORDER)
    identities(d, git)
    for tag in ORDER:
        v = d["arms"][tag]
        wide32.arm(
            v,
            wide32.settings("p8-wide"),
            vector=True,
            tiles=True,
            mixed=True,
        )
        state.validate_gather(v["gather_grid"], True)
        state.modes("vector", v["steps"])
        wide32.proof(rows, v["proof"])
    for run in d["runs"]:
        wide32.timing(rows, run)
    result = panel.summary(d["runs"], order=ORDER)
    result["projections"] = panel.panels.check(d["projections"], source[2])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "result.json"), inputs(a), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Stale mixed attention comparison")
    print("Distributed attention reduction", result)


if __name__ == "__main__":
    main()
