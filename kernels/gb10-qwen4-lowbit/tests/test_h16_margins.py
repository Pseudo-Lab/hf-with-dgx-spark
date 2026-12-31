"""A four-way argmax can be stable even when a generation changes."""

from itertools import product

import h16_margins as margins
import pytest


def item(values):
    return {"scores": values, "choice": "ABCD"[values.index(max(values))]}


def test_bound_and_ties():
    for a, b in product(list(product((-1, 0, 1), repeat=4)), repeat=2):
        row = margins.decision(item(a), item(b))
        assert not (row[1] and row[2])
        assert row[2] == (a.index(max(a)) != b.index(max(b)))
    assert margins.decision(item([1, 2, 0, 0]), item([3, 3, 1, 1])) == (2, False, True)
    assert margins.decision(item([3, 2, 1, 0]), item([9, 8, 7, 6])) == (2, True, False)
    for v in ([1, 2, 3], [1, 2, 3, True], [1, 2, 3, float("nan")]):
        with pytest.raises(ValueError):
            margins.decision(item(v), item([1, 2, 3, 4]))


def test_same_scores_different_later_tokens():
    x = {
        "row": 0,
        "subject": "test",
        "token_id": 109,
        "ids_sha256": "a",
        "choice_correct": True,
        **item([5, 2, 1, 1]),
    }
    old = {
        "row": 0,
        "subject": "test",
        "letter": "A",
        "output": [109, 32],
        "correct": True,
    }
    new = dict(old, letter="other", output=[109, 110], correct=False)
    _, result = margins.paired(x, x, old, new)
    assert result["strictly_stable"] and result["answer_changed_stable"]
    assert result["sequence_changed_stable"] and not result["choice_changed"]
    with pytest.raises(ValueError):
        margins.paired(x, x, old, dict(new, row=1))
    with pytest.raises(ValueError):
        margins.paired(x, x, old, dict(new, letter="A"))
