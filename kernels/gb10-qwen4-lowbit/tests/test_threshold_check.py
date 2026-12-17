"""Replay MTP7 cutoff decisions and exercise the preregistered selection gate."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import threshold_check as check


def sample():
    # Fifteen eight-position verifications leave seven slots to fill.
    return {
        "blocks": [[7, 7, 7] for _ in range(15)] + [[6, 6, 6]],
        "probability": [1.0] * 111,
    }


def test_complete_budget():
    for key in check.CUTS:
        assert check.events(sample(), key) == [16, 111, 111, 111, 0]
    for p in [0.0, 0.45, 0.749999]:
        short = {"blocks": [[1, 1, 1] for _ in range(63)], "probability": [p] * 63}
        assert check.events(short, "A") == [63, 63, 63, 63, 1]


def test_dropped_and_kept():
    for key, (keep, extend) in check.CUTS.items():
        # A final prediction below keep is discarded, one on the cutoff remains.
        d = {
            "blocks": [[2, 1, 1] for _ in range(63)],
            "probability": [extend, keep - 0.000001] * 63,
        }
        assert check.events(d, key) == [63, 126, 63, 63, 1]
        d["probability"] = [extend, keep] * 63
        with pytest.raises(ValueError):
            check.events(d, key)
        d["blocks"] = [[2, 2, 1] for _ in range(62)] + [[2, 2, 2]]
        assert check.events(d, key) == [63, 126, 126, 64, 0]


@pytest.mark.parametrize(
    "bad", [-1.0, False, 1.001, float("inf"), float("nan"), 0.749999]
)
def test_fail_scores(bad):
    d = sample()
    d["probability"][4] = bad
    with pytest.raises(ValueError):
        check.events(d, "A")


@pytest.mark.parametrize(
    "bad",
    [[0, 0, 0], [7, 7, 8], [8, 7, 7], [7, 6, 6], [6, 6, 6], [7, 7, -1], [7, 7, True]],
)
def test_fail_count(bad):
    d = sample()
    d["blocks"][0] = bad
    with pytest.raises(ValueError):
        check.events(d, "A")


def test_truncation():
    for field in ("blocks", "probability"):
        d = sample()
        d[field].pop()
        with pytest.raises(ValueError):
            check.events(d, "A")
    d = sample()
    d["probability"][0] = 0.8
    with pytest.raises(ValueError):
        check.events(d, "A")


def test_policy():
    a = {k: {"gain_pct": 0.9999, "order_pct": [1, 1]} for k in check.CUTS}
    assert check.policy(a) is None
    a["A"]["gain_pct"] = 100
    a["B"]["gain_pct"] = 1
    a["C"] = {"gain_pct": 5, "order_pct": [0, 11]}
    a["E"] = {"gain_pct": 2, "order_pct": [-1, 5]}
    assert check.policy(a) == "B"
    b = deepcopy(a)
    b["C"]["order_pct"][0] = 0.01
    assert check.policy(b) == "C"
