"""Audit completion clocks without reading checkpoints or running the model."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import response_check as c


def test_charge_all_calls_and_distinguish_cost():
    ref = [{"correct": i % 2 == 1, "length": 3} for i in range(20)]
    result = c.metric(ref, [1000 * i for i in range(1, 21)])
    assert result["ms_p95"] == 19000
    assert result["ms_p50"] == 10500
    assert result["seconds_per_correct"] == 21
    assert result["tokens_per_correct"] == 6
    assert result["correct_per_minute"] == pytest.approx(60 / 21)
    assert result["wall_tok_s"] == pytest.approx(60 / 210)
    none = c.metric(ref[:1], [300])
    assert none["correct_per_minute"] == 0
    assert none["seconds_per_correct"] is None
    assert none["tokens_per_correct"] is None
    for bad in ([float("inf")], [True], [-1], [], [1, 1], [0]):
        with pytest.raises(ValueError):
            c.metric(ref[:1], bad)


def test_answer_match():
    ref = {"length": 2, "ids_sha256": "q", "output_sha256": "r", "eos": True}
    item = {
        "output_tokens": 2,
        "ids_sha256": "q",
        "output_sha256": "r",
        "eos": True,
        "first_ns": 3,
        "last_ns": 5,
        "total_ns": 9,
    }
    c.match([item], [ref])
    c.match([dict(item, output_tokens=1, last_ns=3)], [dict(ref, length=1)])
    for change in [
        {"first_ns": 0},
        {"last_ns": 3},
        {"last_ns": 2},
        {"last_ns": 10},
        {"total_ns": 1},
        {"ids_sha256": "x"},
        {"output_tokens": 3},
        {"output_sha256": "x"},
        {"eos": False},
        {"eos": 1},
    ]:
        with pytest.raises(ValueError):
            c.match([item | change], [ref])


def test_bilingual_clocks_are_aggregate_per_pair():
    rows = []
    for task, count in [("kmmlu", 250), ("ko", 100), ("en", 100)]:
        for i in range(count):
            rows.append(
                {
                    "task": task,
                    "row": i,
                    "correct": task != "en" or i % 2 == 0,
                    "total_ms": 500 if task == "ko" else 1000,
                    "length": 6,
                }
            )
    # This helper is run only after the strict paired panel validator.
    setup = {"gguf-q4": {"results": rows[::-1], "verified": "proof"}}
    report = c.report(setup, None, None, False, False)
    both = report["results"][-1]
    assert both["task"] == "both"
    assert both["questions"] == 100 and both["correct"] == 50
    assert both["seconds_per_correct"] == 3
    assert both["ms_p95"] == 1500
    assert both["tokens_per_correct"] == 24
