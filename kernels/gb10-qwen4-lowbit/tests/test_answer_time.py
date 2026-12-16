"""Guard the cohort, token boundaries and total wall denominator without GPUs."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import answer_time as at


def example():
    target = [
        {
            "task": t,
            "subject": "math",
            "row": i,
            "ids_sha256": str(i),
            "output_sha256": "orig",
            "length": n,
            "eos": True,
            "correct": ok,
        }
        for i, (t, n, ok) in enumerate(
            [("en", 1, True), ("ko", 3, False), ("ko", 4, True)]
        )
    ]
    labels = [target[0], dict(target[1], output_sha256="changed"), target[2]]
    timers = [
        {
            "first_ns": 1000000,
            "last_ns": row["length"] * 1000000,
            "total_ns": total * 1000000,
            "output_tokens": row["length"],
            "ids_sha256": row["ids_sha256"],
            "output_sha256": row["output_sha256"],
            "eos": True,
        }
        for row, total in zip(labels, [2, 5, 7], strict=True)
    ]
    return target, labels, timers


def test_all_and_language_cost():
    target, labels, timers = example()
    x = at.measure(target, labels, [2, 5, 7], "all", timers)
    assert x["matching_sequences"] == x["correct"] == 2
    assert x["wrong_seconds"] == 0.005
    assert x["seconds_per_correct"] == 0.007
    assert x["wrong_share"] == 5 / 14
    assert x["first_share"] == 3 / 14
    assert x["first_ms_p50"] == 1
    assert x["decode_seconds"] == 0.005
    assert x["decode_tok_s"] == 1000
    ko = at.measure(target, labels, [2, 5, 7], "ko", timers)
    assert ko["matching_sequences"] == ko["correct"] == 1
    assert ko["questions"] == 2 and ko["seconds_per_correct"] == 0.012
    assert ko["first_share"] == 2 / 12
    en = at.measure(target, labels, [2, 5, 7], "en", timers)
    assert en["decode_tok_s"] is None
    assert en["decode_seconds"] == 0
    assert en["wrong_share"] == 0


def test_external_no_stream_and_no_success(tmp_path):
    target, labels, _ = example()
    x = at.measure(target[:2], labels[:2], [10, 25], "ko")
    assert x["matching_sequences"] == x["correct"] == 0
    assert x["wall_seconds"] == x["wrong_seconds"] == 0.025
    assert x["seconds_per_correct"] is None
    assert (
        x["decode_seconds"]
        is x["first_share"]
        is x["first_ms_p50"]
        is x["decode_tok_s"]
        is None
    )
    file = tmp_path / "out.csv"
    at.export([x], file, True)
    at.export([x], file, False)
    with pytest.raises(ValueError, match="Stale"):
        at.export([dict(x, correct=1)], file, False)


@pytest.mark.parametrize("key", ["task", "subject", "row", "ids_sha256"])
def test_input_changed(key):
    target, labels, timers = example()
    labels[1][key] = "other"
    with pytest.raises(ValueError, match="Different input"):
        at.measure(target, labels, [2, 5, 7], "all", timers)


def test_wrong_elapsed_or_output():
    target, labels, timers = example()
    with pytest.raises(ValueError, match="Unpaired"):
        at.measure(target, labels, [2, 5], "all", timers)
    with pytest.raises(ValueError, match="Different elapsed"):
        at.measure(target, labels, [2, 5, 8], "en", timers)
    with pytest.raises(ValueError, match="Different answer"):
        at.measure(target, target, [2, 5, 7], "all", timers)
    with pytest.raises(ValueError, match="Unknown task"):
        at.measure(target, labels, [2, 5, 7], "nonexistent", timers)


def test_chart_coverage():
    from xml.etree import ElementTree

    row = {
        "profile": "reference",
        "matching_sequences": 450,
        "task": "all",
        "questions": 450,
        "correct": 300,
        "wrong_share": 0.25,
        "seconds_per_correct": 2.4,
    }
    peer = dict(
        row, profile="gguf-head", correct=0, seconds_per_correct=None, wrong_share=1
    )
    svg = at.answer_clock.draw([row, peer])
    root = ElementTree.fromstring(svg)
    assert root.tag.endswith("svg") and "2.400" in svg and "—" in svg
    for rows in [
        [row, row],
        [peer],
        [dict(row, wrong_share=1.1)],
        [dict(row, questions=449)],
        [dict(row, profile="unknown")],
    ]:
        with pytest.raises(ValueError):
            at.answer_clock.draw(rows)


def test_gain_resamples_math_pairs():
    target, _, _ = example()
    # Samples contain one translation pair and one separate choice question.
    target[1] = dict(target[1], row=0)
    target[2] = dict(target[2], task="kmmlu")
    keys, values = at.cluster(target, [2, 5, 7])
    assert keys == [("", 0), ("math", 2)]
    assert values == [(1, 7), (1, 7)]
    series = {
        "reference": (target, [2, 5, 7]),
        "faster": (target, [1, 2.5, 3.5]),
        "changed": ([dict(x, correct=True) for x in target], [2, 5, 7]),
        "none": ([dict(x, correct=False) for x in target], [2, 5, 7]),
    }
    rows = at.gains(series, repeats=100, counts={"": 1, "math": 1})
    assert [r["gain"] for r in rows] == [1, 2, 1.5, None]
    assert rows[1]["lo"] == rows[1]["hi"] == 2
    assert rows[1]["faster_requests"] == 3
    assert rows[2]["clusters"] == 2
    assert rows[3]["undefined"] == 100 and rows[3]["lo"] is rows[3]["hi"] is None
    with pytest.raises(ValueError, match="task mix"):
        at.gains(series, repeats=10)
    with pytest.raises(ValueError, match="Incomplete"):
        at.cluster(target[1:], [2, 5])
    with pytest.raises(ValueError, match="Duplicate"):
        at.cluster([*target, target[0]], [2, 5, 7, 8])
    with pytest.raises(ValueError, match="Mismatched"):
        at.gains(
            {**series, "other": ([*target[:2], dict(target[2], row=4)], [2, 5, 7])},
            repeats=10,
            counts={"": 1, "math": 1},
        )
