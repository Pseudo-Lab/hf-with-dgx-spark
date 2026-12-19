"""Independent checks for the Qwen4 factorial and long-stream protocols."""

import itertools
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence as ev
import limits_check
import sensitivity


def test_counterfactual_weights_equal_all_orders():
    # Interactions make equal weighting by subset (instead of by order) wrong.
    scores = [(k**3 + 17 * k) % 23 for k in range(64)]
    deltas = [[] for _ in range(6)]
    for order in itertools.permutations(range(6)):
        bits = 0
        for g in order:
            more = bits | 1 << g
            deltas[g].append(scores[more] - scores[bits])
            bits = more
    total = []
    for i, values in enumerate(deltas):
        observed = sensitivity.effects(scores, i)
        assert observed["average"] == pytest.approx(sum(values) / 720)
        assert (observed["min"], observed["max"]) == (min(values), max(values))
        total.append(observed["average"])
    assert math.fsum(total) == pytest.approx(scores[-1] - scores[0])


def test_decoder_limits():
    cases = limits_check.CASES
    assert cases[0] == cases[-1]
    assert all(1 <= a + b - 1 <= 2048 for a, b in cases)
    assert {(2049 - n, n) for n in range(1, 9)}.issubset(cases)
    assert {(1, 2048), (2048, 1), (2047, 2), (2046, 3)}.issubset(cases)


def test_cache_counts():
    data = ev.read(ev.OUT / "reference.json")
    short = data["traces"]["short"]["cache"]
    assert ev.cache_size(short, 176) > 0
    with pytest.raises(ValueError, match="Cache extent"):
        ev.cache_size(short, 177)
    short.pop("length")
    with pytest.raises(ValueError, match="Incomplete cache"):
        ev.cache_size(short, 176)


def test_sensitivity_rejects_nonoption():
    row = {
        "token_ids": [12] * 250,
        "choices": "A" * 250,
        "choice_correct": "1" * 250,
        "correct": "0" * 250,
        "logits_sha256": "0" * 64,
        "mean_kl": 1.5,
    }
    scores = sensitivity.scores(row)
    assert scores["other"] == scores["choice"] == 250
    assert scores["first"] == 0
    row["correct"] = "1" * 250
    with pytest.raises(ValueError, match="Non-option"):
        sensitivity.scores(row)
