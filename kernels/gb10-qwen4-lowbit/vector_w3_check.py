"""Verify the full route sequence and both directions of each cyclic W3 layer."""

import argparse
import json
from pathlib import Path

import evidence as ev
import state_code_check as state

SOURCES = state.SOURCES | {"vector_w3_check.py", "vector_w3_run.py"}
OUT = state.OUT.parent / "vector-w3"
PROFILE = "ring-mid"
SIZE = state.SIZE
ORDER = ("routes", "vectors", "vectors", "routes")
options = state.options
sources = state.sources


def layout(key):
    ev.check(key in ORDER, "Unknown W3 activation layout")
    if key == "routes":
        return ["w3_up4", "w3_down"] * 40
    return ["gather_vectors", "w3_vectors_up", "w3_vectors_down"] * 40


def setup(arm, key):
    ev.check(
        arm["policy"] == key and arm["experts"] == layout(key), "Wrong W3 dispatch"
    )
    # Both captures must use the same four-step, 16-warp state update.
    state.setup(arm | {"policy": "p4w16"}, "p4w16")


def audit(d, profile, inputs, git):
    ev.check(profile == PROFILE, "Expected cyclic W3")
    return state.audit(
        d, profile, inputs, git, order=ORDER, files=SOURCES, inspect=setup
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(
        ev.read(a.folder / (PROFILE + ".json")), PROFILE, sources(a, PROFILE), a.git
    )
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(result == ev.read(path), "Stale vector W3 summary")
    print("Vector W3", result)
