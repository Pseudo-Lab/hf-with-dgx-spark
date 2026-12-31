"""Separate the measured throughput of a whole group from one sequence."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import book_check as check
import book_inputs as book


def data(size):
    rows = [
        {"prompt": 2048 - j % 2, "output_sha256": f"{j:064x}"}
        for j in range(book.SAMPLES)
    ]
    shots = []
    for j in range(0, len(rows), size):
        shots.append(
            {
                "first": j,
                "tokens": [t["output_sha256"] for t in rows[j : j + size]],
                "ttft": 500_000_000 * size,
                "decode": 10_000_000 * (book.TG - 1),
                "total": 500_000_000 * size + 10_000_000 * book.TG,
                "steps": None,
            }
        )
    return rows, shots


@pytest.mark.parametrize("size", [1, book.WIDTH])
def test_words(size):
    rows, shots = data(size)
    result = check.series("single" if size == 1 else "ten", shots, rows)
    assert result["decode_tok_s"] == 100 * size
    assert result["per_slot_tok_s"] == 100
    assert result["input_tok_s"] == 4095
    assert result["groups"] * size == book.SAMPLES
    assert 0 < result["total_tok_s"] < result["decode_tok_s"]
    assert result["decode_sd"] == 0


@pytest.mark.parametrize(
    "change", ["tokens", "count", "first", "under", "clock", "draft", "repeat"]
)
def test_invalid(change):
    rows, shots = data(book.WIDTH)
    x = shots[0]
    if change == "tokens":
        x["tokens"].reverse()
    if change == "count":
        x["tokens"].pop()
    if change == "first":
        x["first"] = False
    if change == "under":
        x["total"] -= 10_000_001
    if change == "clock":
        x["decode"] = float("nan")
    if change == "draft":
        x["steps"] = {}
    if change == "repeat":
        shots.pop()
    with pytest.raises(ValueError):
        check.series("ten", shots, rows)
