"""Do not treat translations as independent questions or drop failed answers."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paired as p


def test_holm_step_down_monotone_and_ties():
    assert p.holm([0.04, 0.001, 0.025, 0.03]) == pytest.approx(
        [0.075, 0.004, 0.075, 0.075]
    )
    assert p.holm([0.04, 0.04, 0.4, 1.0]) == pytest.approx([0.16, 0.16, 0.8, 1.0])
    with pytest.raises(ValueError):
        p.holm([float("nan")])


def test_pairs_strata_and_percentiles():
    a = list(p.draws([3, 4, 1], 17, 91))
    assert a == list(p.draws([3, 4, 1], 17, 91))
    for draw in a:
        assert len(draw) == 8 and max(draw[:3]) < 3 and min(draw[3:7]) >= 3
        assert max(draw[3:7]) < 7 and draw[7] == 7
    assert p.interval([]) is None
    assert p.interval([3]) == [3, 3]
    assert p.interval(range(41)) == [1, 39]
    assert p.interval([2, 4]) == pytest.approx([2.05, 3.95])


def test_token_cost_charges_attempts():
    a = [(1, 2), (0, 4)]
    b = [(0, 10), (1, 2)]
    idx = [[0, 0], [0, 1], [1, 1]]
    s = p.contrast(a, b, p.aggregates(a, idx), p.aggregates(b, idx))
    assert s["gained"] == s["lost"] == 1
    assert s["cost_ratio"] == 2
    assert s["undefined_cost_draws"] == 2
    assert s["cost_interval"] == [2, 2]
    assert s["delta_interval_pp"] == pytest.approx([-95, 95])
    assert p.ratios((0, 12), (1, 10)) is None
    assert p.ratios((2, 3), (0, 5)) is None


def example(task, i, length=4, correct=True, subject=None):
    return {
        "task": task,
        "row": i,
        "length": length,
        "correct": correct,
        "subject": subject,
    }


def test_translation_join():
    a = example("ko", 1)
    b = example("en", 1, length=10, correct=False)
    assert p.outcomes([a, b])["both"][1] == (0, 14)
    with pytest.raises(ValueError, match="pair"):
        p.outcomes([a, dict(b, row=2)])
    with pytest.raises(ValueError, match="Repeated"):
        p.outcomes([a, b, b])


def test_joint_fixed_family():
    rows = [
        example("kmmlu", j, subject=k)
        for k, n in p.holdout.COUNTS.items()
        for j in range(n)
    ]
    rows.extend(example(language, j) for j in range(100) for language in ("ko", "en"))
    panel = dict.fromkeys(p.ALL, rows)
    panel["channel-4"] = [dict(r, correct=r["task"] != "ko") for r in rows[::-1]]
    results = p.compute(panel, repeats=9)
    assert len(results) == 136
    assert len(set(p.PAIRS)) == 34
    assert set(p.PEERS) == p.es.ALLOWED
    for r in results:
        if r["candidate"] == "channel-4" and r["metric"] in ("ko", "both"):
            assert r["delta_pp"] == -100 and r["lost"] == 100
            assert r["p_holm"] < 0.05
            assert r["cost_interval"] is None
        elif "channel-4" not in (r["candidate"], r["baseline"]):
            assert r["delta_interval_pp"] == [0, 0]
            assert r["cost_ratio"] == 1
            assert r["p_holm"] == 1
    del panel["vllm-7"]
    with pytest.raises(ValueError, match="Incomplete"):
        p.compute(panel, repeats=3)
