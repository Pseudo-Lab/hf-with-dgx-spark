"""Submission, prefill and delivery use one monotonic clock."""

import pytest

from queue_access import delay


def _row(a, b, c):
    return {
        "start_ns": a * 1_000_000,
        "first_ns": b * 1_000_000,
        "last_ns": c * 1_000_000,
    }


def test_first_percentiles_are_pooled():
    values = [_row(0, 10, 50)] * 19 + [_row(5000, 8000, 9000)]
    stats = delay(values)
    assert stats["requests"] == 20
    assert stats["first_by_5s"] == 19
    assert stats["first_p95_ms"] == 10
    assert stats["last_p95_ms"] == 50
    assert stats["start_p50_ms"] == 0
    assert stats["start_to_first_mean_ms"] == (19 * 10 + 3000) / 20
    assert stats["before_start_fraction"] == 5000 / 8190


@pytest.mark.parametrize("values", [(-1, 1, 2), (0, 2, 1), (5, 4, 6), (1.1, 2, 3)])
def test_invalid_durations(values):
    with pytest.raises(ValueError, match="Bad timing"):
        delay([_row(*values)])
