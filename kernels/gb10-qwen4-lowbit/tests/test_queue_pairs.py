"""Keep a one-to-one mapping when comparing two independent queue runs."""

from copy import deepcopy

import pytest

import queue_pairs as qp


def trial():
    entry = {
        "slot": 0,
        "tokens": 5,
        "first_step": 1,
        "last_step": 5,
        "first_ns": 100,
        "last_ns": 250,
        "start_ns": 2,
        "output_sha256": "4" * 64,
    }
    row = dict.fromkeys(
        (
            "profile",
            "revision",
            "cache",
            "inputs",
            "answers",
            "tiers",
            "traces",
            "capacity",
            "width",
            "full",
            "checked_moves",
        ),
        "id",
    )
    row["runs"] = [{"kmmlu": {"items": [entry], "total_ns": 300, "steps": 6}}]
    row["waves"] = [{"proof": [1], "runs": [{"ns": 12, "first": "x", "width": 8}]}]
    return row


def test_clock_only():
    before = trial()
    now = deepcopy(before)
    now["runs"][0]["kmmlu"]["items"][0].update(first_ns=80, last_ns=240)
    now["waves"][0]["runs"][0]["ns"] = 40
    assert len(qp.matched(before, now)) == 1


@pytest.mark.parametrize(
    "field",
    [
        "profile",
        "revision",
        "cache",
        "answers",
        "inputs",
        "tiers",
        "traces",
        "width",
        "full",
        "waves",
        "checked_moves",
        "runs",
    ],
)
def test_pairing(field):
    now = trial()
    now[field] = None
    with pytest.raises(ValueError, match="schedule"):
        qp.matched(trial(), now)


@pytest.mark.parametrize(
    "field", ["output_sha256", "slot", "tokens", "first_step", "last_step"]
)
def test_schedule(field):
    now = trial()
    now["runs"][0]["kmmlu"]["items"][0][field] = True
    with pytest.raises(ValueError):
        qp.matched(trial(), now)


def test_differences():
    x = [
        {"first_ns": f * 10**9, "last_ns": v * 10**9}
        for f, v in [(1, 8), (3, 7), (6, 14)]
    ]
    y = [
        {"first_ns": f * 10**9, "last_ns": v * 10**9}
        for f, v in [(2, 6), (3, 6), (4, 16)]
    ]
    result = qp.interval(x, y)
    assert result["last_earlier"] == 2
    assert result["first_earlier"] == 1
    assert result["first_tied"] == 1
    assert result["last_saved_median_s"] == 1
    assert result["first_saved_min_s"] == -1
    with pytest.raises(ValueError):
        qp.interval(x, y[:2])
