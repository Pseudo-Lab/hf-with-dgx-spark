"""Keep translation pairs, both timing orders and all failures within each resample."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compact_timing as timing


def labels():
    return [
        {"row": 0, "task": "kmmlu", "subject": "math", "correct": True},
        {"row": 0, "task": "en", "subject": "", "correct": False},
        {"row": 0, "task": "ko", "subject": "", "correct": True},
    ]


def study(rows, left, right):
    return timing.contrast(rows, left, right, counts={"": 1, "math": 1}, repeats=8)


def test_ratio_of_pooled_time():
    v = study(labels(), [[4, 1, 3], [6, 5, 1]], [[2, 2, 1], [3, 1, 1]])
    assert v["questions"] == 3 and v["groups"] == 2
    assert v["gain_pct"] == 100 and v["faster"] == 3 and v["both_faster"] == 1
    assert v["question_ci95_pct"] == [100.0, 100.0]
    assert v["order_pct"] == [pytest.approx(60), pytest.approx(140)]


@pytest.mark.parametrize("field", ("duplicate", "missing", "time", "count", "order"))
def test_reject(field):
    rows = labels()
    x = [[4, 1, 3], [6, 5, 1]]
    y = [[2, 2, 1], [3, 1, 1]]
    if field == "duplicate":
        rows[1]["task"] = "ko"
    if field == "missing":
        rows[1]["row"] = 1
    if field == "time":
        y[0][1] = False
    if field == "count":
        x[0].pop()
    if field == "order":
        y.pop()
    with pytest.raises(ValueError):
        study(rows, x, y)
