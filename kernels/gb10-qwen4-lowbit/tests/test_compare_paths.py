"""Guard the serial comparison against invalid times and invalid percentile ordering."""

import pytest

import compare_paths as c


def rows():
    return [
        {
            "path": "reference",
            "task": task,
            "questions": n,
            "tokens": n * 3,
            "correct": n,
            "matching_sequences": n,
            "wall_seconds": n,
            "wall_tok_s": 3,
            "correct_per_minute": 60,
            "ms_p50": 500,
            "ms_p95": 2000,
            "wrong_seconds": 0,
        }
        for task, n in c.TASKS.items()
    ]


def test_observed_time_order():
    data = c.records(rows(), ["reference"])
    assert data["all"]["reference"]["ms_p50"] == 500


@pytest.mark.parametrize(
    "bad",
    [
        {"ms_p50": 0},
        {"ms_p50": 2001},
        {"ms_p95": float("nan")},
        {"ms_p95": 450001},
        {"wrong_seconds": -1},
        {"wrong_seconds": 451},
        {"wrong_seconds": float("inf")},
    ],
)
def test_invalid_completion_time(bad):
    d = rows()
    d[0].update(bad)
    with pytest.raises(ValueError, match="rate"):
        c.records(d, ["reference"])
