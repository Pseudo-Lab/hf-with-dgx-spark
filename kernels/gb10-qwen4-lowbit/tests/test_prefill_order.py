"""Typed controls for the 128-slot prefill experiment."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prefill_order_check as check


def test_issue_order_and_eight_calls():
    assert check.ORDER == "ABCDDCBA"
    assert check.ARMS == {
        "A": (False, False),
        "B": (True, False),
        "C": (True, True),
        "D": (False, True),
    }
    for i in (True, 8, -1, 1.0):
        with pytest.raises(ValueError):
            check.order(i)
    assert check.route_summary([[]]) == [0, 0, 0]
    assert check.route_summary([[257, 258, 513, 514, 769]]) == [5, 2, 5]
    assert check.route_summary([[257, 513, 769, 258, 514]]) == [5, 2, 2]


def example(step):
    fixed = [{"prompt": 100, "output_sha256": str(i)} for i in range(128)]
    ids = list(range(128)) if step < 4 else list(range(127, -1, -1))
    code = check.ORDER[step]
    clustered = code in "BC"
    shared = code in "CD"
    row = {
        "step": step,
        "arm": code,
        "head": shared,
        "cluster": clustered,
        "groups": [8] * 16,
        "plans": 640,
        "clustered": 640 * clustered,
        "routed": 640,
        "head_calls": 16 * shared,
        "screened": 8064,
        "wide_projected": 8064,
        "peak_bytes": 200,
        "reserved_bytes": 300,
        "full": check.ev.fingerprint([fixed[i] for i in ids]),
        "schedule": check.ev.fingerprint(clustered),
        "canonical": "f" * 64,
        "singles": [[3, 1, 1 if clustered else 2] for _ in range(640)],
        "timed": [
            {
                "requests": ids,
                "count": 64,
                "output_sha256": list(map(str, ids)),
                "ttft_ms": 18.0,
                "decode_ms": 38.0,
                "total_ms": 57.0,
            }
        ],
    }
    return row, fixed


@pytest.mark.parametrize("i", range(8))
def test_preserve_order_reference_and_coverage(i):
    row, fixed = example(i)
    check.validate(row, fixed, i, 100)
    for k, bad in (
        ("step", i + 1),
        ("arm", "?"),
        ("cluster", int(row["cluster"])),
        ("head", not row["head"]),
        ("groups", [16] * 8),
        ("plans", 641),
        ("clustered", False),
        ("head_calls", 17),
        ("full", "f" * 64),
        ("schedule", "1" * 63),
        ("canonical", "x" * 64),
        ("singles", []),
        ("wide_projected", 0),
        ("peak_bytes", 301),
    ):
        with pytest.raises(ValueError):
            check.validate(row | {k: bad}, fixed, i, 100)
    for triplet in (
        [1, 2, 1],
        [1, 1, 2],
        [1, 0, 0],
        [2, 1, 0],
        [1, 1, True],
        [2049, 1, 1],
    ):
        changed = deepcopy(row)
        changed["singles"][1] = triplet
        with pytest.raises(ValueError):
            check.validate(changed, fixed, i, 100)
    changed = deepcopy(row)
    changed["timed"][0]["requests"].reverse()
    with pytest.raises(ValueError):
        check.validate(changed, fixed, i, 100)


def test_reject_alternating_singletons_in_clustered_arm():
    row, fixed = example(1)
    row["singles"][1] = [3, 2, 3]
    with pytest.raises(ValueError):
        check.validate(row, fixed, 1, 100)
