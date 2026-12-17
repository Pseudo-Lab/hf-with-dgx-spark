"""Protect the paired token comparison, including prefix-only differences."""

import pytest

import qwengine_splits as q


def test_split():
    assert q.split([1, 2], [1, 2]) == 0
    assert q.split([1, 2, 3], [1, 2, 5]) == 3
    assert q.split([1, 2], [1, 2, 6]) == 3
    assert q.split([4, 5], [0, 5]) == 1


def test_triangle():
    records = {
        "public": {
            k: [
                {
                    "ids_sha256": "p",
                    "output_tokens": 8,
                    "output_sha256": k,
                    "eos": False,
                }
            ]
            for k in "abc"
        }
    }
    values = {"a_b": [2], "a_c": [3], "b_c": [2]}
    assert len(q.audit(records, {"public": values})) == 3
    for i in (0, 1, 9, True):
        with pytest.raises(ValueError):
            q.audit(records, {"public": {**values, "b_c": [i]}})
