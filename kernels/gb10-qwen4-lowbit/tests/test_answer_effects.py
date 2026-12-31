"""Offline checks for answer transitions and strict A..D rank margins."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import answer_effects as effect


def question(token, good, **fields):
    z = {
        "task": "kmmlu",
        "ids_sha256": "same input",
        "output_sha256": token,
        "length": 3,
        "eos": True,
        "correct": good,
        "choice": good,
        "first": good,
        "letter": "A" if good else "other",
        "option_logits": [4, 2, 1, 0],
    }
    return {**z, **fields}


def test_transitions_are_exhaustive():
    a = [question(i, v) for i, v in enumerate((True, True, False, False, True, True))]
    b = [
        a[0],
        question(10, True),
        question(11, False),
        question(12, True),
        question(13, False),
        question(14, False, letter="B", eos=False),
    ]
    r = effect.compare(a, b)
    for k in (
        "same_output",
        "changed_both_right",
        "changed_both_wrong",
        "gained",
        "lost_unreadable",
        "lost_other_letter",
    ):
        assert r[k] == 1
    assert (r["lost"], r["tokens"], r["incorrect_tokens"], r["lost_tokens"]) == (
        2,
        18,
        9,
        6,
    )
    with pytest.raises(ValueError):
        effect.compare([a[0]], [question(0, False)])
    with pytest.raises(ValueError):
        effect.compare(a, b[:-1])
    with pytest.raises(ValueError):
        effect.compare(a, [dict(a[0], ids_sha256="other"), *b[1:]])


@pytest.mark.parametrize(
    "eos,tagged,number,why",
    [
        (False, True, False, "limit"),
        (True, True, False, "number"),
        (True, False, True, "format_only"),
        (True, False, False, "format_and_value"),
    ],
)
def test_math(eos, tagged, number, why):
    assert (
        effect.loss(
            question(9, False, task="ko", eos=eos, tagged=tagged, last_number=number)
        )
        == why
    )


def test_centered_gap_and_ties():
    a = question(0, True)
    b = question(1, False, choice=True, option_logits=[-4, -6, -7, -8])
    tie = question(2, True, option_logits=[2, 2, 1, 0])
    changed = question(3, False, option_logits=[0, 2, 1, 0])
    large = question(4, True, option_logits=[6, 2, 1, 0])
    stats = effect.margin([(a, b), (a, tie), (tie, changed), (large, large)])
    assert stats["under_1"]["rank_changes"] == 1
    assert stats["at_least_4"]["certified"] == 1
    middle = stats["1_to_4"]
    assert middle["n"] == 2
    assert middle["certified"] == middle["certified_but_changed_output"] == 1
    assert middle["lost_with_same_rank"] == middle["lost_with_restricted_correct"] == 1
    with pytest.raises(ValueError):
        effect.rank(dict(a, choice=False))
    with pytest.raises(ValueError):
        effect.rank(dict(a, option_logits=[float("nan")] * 4))
