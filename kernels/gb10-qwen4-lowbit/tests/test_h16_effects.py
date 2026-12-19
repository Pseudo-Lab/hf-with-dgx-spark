import pytest

import h16_effects as h


def rows():
    return [
        {"subject": "Math", "row": i, "letter": "A", "correct": True}
        for i in range(250)
    ]


def test_recovered_format_and_lost_answers():
    a, b = rows(), rows()
    for i in [0, 2]:
        a[i].update(letter="other", correct=False)
    for i in [1, 2]:
        b[i].update(letter="other", correct=False)
    b[3].update(letter="B", correct=False)
    w = h.partition(a, b)
    assert w["both"] == {"n": 247, "old": 247, "new": 246, "gained": 0, "lost": 1}
    assert w["before_only"]["lost"] == 1 and w["after_only"]["gained"] == 1
    assert w["neither"]["n"] == 1


@pytest.mark.parametrize(
    "values",
    [
        {"subject": "Other"},
        {"row": 4},
        {"ids_sha256": "0" * 64},
        {"letter": "B"},
        {"letter": "other"},
        {"correct": False},
        {"correct": 1},
    ],
)
def test_bad_grade_or_order(values):
    a, b = rows(), rows()
    b[0].update(values)
    with pytest.raises(ValueError):
        h.partition(a, b)
