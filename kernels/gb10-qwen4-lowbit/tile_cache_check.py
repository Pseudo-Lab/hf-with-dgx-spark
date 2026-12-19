"""Verify W3 expert load policy at a fixed graph width on GB10."""

import argparse
import json
from pathlib import Path

import column_tiles_check as column
import evidence as ev
import mixed_panel_check as mixed
import predicated_check as base
import row_norm_check as norm
import state_vector_check as state
import vocab32_check as wide

OUT = wide.OUT.parent / "tile-cache"
ORDER = ("ordinary", "stream")
TRIALS = ORDER + ORDER[::-1]
SOURCES = norm.SOURCES | column.SOURCES | {"tile_cache_check.py", "tile_cache_run.py"}
KEYS = ("w3_vector_tiles_up", "w3_vector_tiles_down")
options = base.options
inputs = base.inputs
PREVIOUS = "074dd2e985c586616dd172f5cdb398156d059bf7"
BEFORE = norm.AFTER
AFTER = "f89312a2b9d8b7815ec4f6b9dab8d94c0a9908b179a1d20a70f5debf292a1782"


def launches(row, tag):
    expected = [
        [tag, k, 16 * (j + 1), 256, 128, 8]
        for _ in range(40)
        for j, k in enumerate(KEYS)
    ]
    ev.check(row["weights"] == expected, "Wrong W3 handle or grid")


def audit(d, source, git):
    gold = base.target(d, source, git, SOURCES, ORDER)
    base.identities(d, git, revision=PREVIOUS, before=BEFORE, after=AFTER, order=ORDER)
    for tag in ORDER:
        row = d["arms"][tag]
        wide.arm(row, wide.settings("p8-wide"), vector=True, tiles=True, mixed=True)
        norm.layout(row, True)
        launches(row, tag)
        state.validate_gather(row["gather_grid"], True)
        state.modes("vector", row["steps"])
        wide.proof(gold, row["proof"])
    for run in d["runs"]:
        wide.timing(gold, run)
    out = mixed.summary(d["runs"], order=ORDER)
    out["projection"] = column.projection(d["projection"], order=ORDER)
    out["routes"] = column.distribution(d["routes"])
    return out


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
    ev.check(ev.read(path) == result, "Changed W3 cache experiment")
    print(result)


if __name__ == "__main__":
    main()
