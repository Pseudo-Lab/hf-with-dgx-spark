"""CPU-only checks for pairing, timing and coverage."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import operator_summary as report


def sample():
    return {
        "control_us": [3.0] * 6 + [1.0] * 6,
        "candidate_us": [1.0] * 12,
        "speedup": 2.0,
    }


def test_pairs_and_table():
    cases = {
        op: {"/".join(map(str, shape)): sample() for shape in shapes}
        for op, shapes in report.EXPECTED.items()
    }
    rows = report.table(cases).splitlines()
    assert len(rows) == 57
    assert "experts,8,3,4,,,2.0,1.0,2.0,1.0,2.0,3.0,6" in rows
    assert "causal,2,,,1024,,2.0,1.0,2.0,1.0,2.0,3.0,6" in rows
    assert "recurrent,8,,,,1,2.0,1.0,2.0,1.0,2.0,3.0,6" in rows
    cases["shared"].pop("4")
    with pytest.raises(ValueError, match="shared"):
        report.table(cases)


@pytest.mark.parametrize("invalid", (True, 0, -1, float("nan"), float("inf")))
def test_bad_timing(invalid):
    data = sample()
    data["control_us"][3] = invalid
    with pytest.raises(ValueError):
        report.intervals(data)


def test_stale_speed():
    with pytest.raises(ValueError):
        report.intervals(dict(sample(), speedup=3.0))
    with pytest.raises(ValueError):
        report.intervals(dict(sample(), candidate_us=[1.0] * 13))
