"""The comparison must keep every accepted proposal and clock in order."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ple_check as check


def test_captures():
    actual = ["ple_grams", "ple_residual"] * 69
    check.histories(actual, "ple")
    check.histories([], "serial")
    for names in (actual[::-1], actual[2:], actual * 2):
        with pytest.raises(ValueError, match="capture"):
            check.histories(names, "ple")
    with pytest.raises(ValueError, match="capture"):
        check.histories(actual, "serial")


def sample(n):
    return {
        "tokens": 4,
        "total_ns": n + 11,
        "first_ns": 10,
        "last_ns": n + 10,
        "cache": "test",
        "events": [[3, 3, 3, 0]],
        "series_blocks": 0,
    }


def test_changed_events():
    gold = sample(12)
    check.clocks(sample(10), gold)
    for patch in [
        {"events": [[3, 3, 2, 0]]},
        {"events": [[3, 3, 3, 1]]},
        {"cache": "unknown"},
        {"first_ns": True},
        {"last_ns": 10},
        {"total_ns": 0},
        {"series_blocks": 1},
        {"series_blocks": False},
    ]:
        with pytest.raises(ValueError):
            check.clocks({**gold, **patch}, gold)


def test_timing():
    runs = [
        {
            "method": m,
            "samples": {
                t: sample(50 if m == "ple" else 100) for t in check.spec.LIMITS
            },
        }
        for m in check.ORDER
    ]
    rows = check.timing(runs)
    assert len(rows) == 4
    for row in rows:
        assert row["decode_ratio"] == row["gain_median"] == 2.0
        assert row["improved"] == row["pairs"] == 8
        assert row["total_ratio"] == pytest.approx(111 / 61)
    for changed in (runs[:-2], runs[::-1][1:], runs[1:] + runs[:1]):
        with pytest.raises(ValueError):
            check.timing(changed)
