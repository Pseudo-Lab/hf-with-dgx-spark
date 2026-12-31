"""The same arithmetic question must have the same draw in both languages."""

from copy import deepcopy

import pytest

import compare_intervals as ci

COUNTS = {"": 3, "a": 2, "b": 1}
TASKS = {"all": 9, "kmmlu": 3, "en": 3, "ko": 3}


def inputs():
    questions = []
    for subject in ("a", "b"):
        for i in range(COUNTS[subject]):
            questions.append(
                {"row": i, "subject": subject, "task": "kmmlu", "correct": bool(i)}
            )
    for task in ("ko", "en"):
        for i in range(3) if task == "ko" else reversed(range(3)):
            questions.append(
                {"row": i, "subject": "m", "task": task, "correct": bool(i)}
            )
    return questions, [1000.0] * 9


def test_draw_once():
    plan = ci.schedule(COUNTS, 100)
    assert plan == ci.schedule(COUNTS, 100)
    assert plan["ko"] == plan["en"]
    assert all(draw[-1] == 2 and max(draw[:2]) < 2 for draw in plan["kmmlu"])
    sample = ci.samples(*inputs(), plan, COUNTS)
    assert sample["en"] == sample["ko"]
    assert all(t == 9000 for _, t in sample["all"])
    assert len({n for n, _ in sample["ko"]}) > 1


def test_paired_bands():
    ref = inputs()
    changed = deepcopy(ref)
    for r in changed[0]:
        if r["task"] == "en":
            r["correct"] = not r["correct"]
    # Every arithmetic question has exactly one correct language in the new path.
    plan = ci.schedule(COUNTS, 16)
    s = ci.samples(*changed, plan, COUNTS)
    assert all(a[0] + b[0] == 3 for a, b in zip(s["en"], s["ko"], strict=True))
    series = {"a": ref, "b": changed, "c": ref}
    report = ci.compare(series, TASKS, counts=COUNTS, repeats=64)
    for pairs in report.values():
        assert pairs["a/c"] == [0] * 4
        x, y, z, t = pairs["a/b"]
        assert pairs["b/c"] == [-y, -x, -t, -z]
    assert report["ko"]["a/b"] == [0] * 4
    assert report["en"]["a/b"] != [0] * 4


def test_all_times_matter():
    # Faster wrong answers count toward the total.
    assert ci.interval([(1, 2)] * 8, [(3, 5)] * 8, 4) == [50, 50, 3, 3]
    assert ci.rates([(0, 1000), (1, 2000)]) == [(0, 0), (1, 30)]
    with pytest.raises(ValueError):
        ci.interval([(1, 2)] * 2, [(3, 5)], 4)


@pytest.mark.parametrize("bad", ["missing", "duplicate", "grade", "time", "size"])
def test_reject_bad_panel(bad):
    questions, times = inputs()
    if bad == "missing":
        questions.pop()
        times.pop()
    if bad == "duplicate":
        questions[-1]["row"] = 1
    if bad == "grade":
        questions[-1]["correct"] = 1
    if bad == "time":
        times[-1] = float("inf")
    tasks = TASKS if bad != "size" else {**TASKS, "all": 8}
    with pytest.raises(ValueError):
        ci.compare({"a": (questions, times)}, tasks, counts=COUNTS, repeats=8)
