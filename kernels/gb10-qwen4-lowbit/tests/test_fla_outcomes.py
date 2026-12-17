"""Regression checks for gate comparisons without token histories in the repo."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fla_outcomes_check as audit


def paired():
    path = audit.final_summary.DEST / "reference.json"
    ref = audit.ev.read(path)["results"]
    ordinary = audit.ev.read(audit.gates.probe.DEFAULT / "ordinary.json")["quality"]
    return ref, ordinary


def test_common():
    assert audit.common([], []) == 0
    assert audit.common([5, 3, 2], [5, 1, 2]) == 1
    assert audit.common([5, 3], [5, 3]) == 2


def test_agreement():
    ref, ordinary = paired()
    rows = {"torch": ref, "ordinary": ordinary["results"], "fla": ref}
    joint = audit.overlap(rows)
    assert joint["all"]["all_three_identical_ids"] == 218
    assert joint["all"]["all_three_different_ids"] == 0
    assert joint["all"]["correct_patterns"]["wlw"] == 17
    assert joint["all"]["correct_patterns"]["lwl"] == 16
    assert sum(joint["all"]["correct_patterns"].values()) == 450


@pytest.mark.parametrize("change", ["prompt", "grade", "length"])
def test_reject_conflicts(change):
    ref, _ = paired()
    other = copy.deepcopy(ref)
    if change == "prompt":
        other[0]["ids_sha256"] = "9" * 64
    elif change == "grade":
        other[-1]["correct"] = not other[-1]["correct"]
    else:
        other[0]["length"] += 1
    with pytest.raises(ValueError):
        audit.consistent(ref, other)
