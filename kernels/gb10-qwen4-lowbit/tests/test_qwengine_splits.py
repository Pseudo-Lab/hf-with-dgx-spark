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


@pytest.mark.parametrize("count", [2, 3, 4, 5])
def test_any_panel(count):
    from itertools import combinations

    samples = {
        "a": [1, 1, 2, 3],
        "b": [1, 1, 2, 5],
        "c": [0, 1, 2, 3],
        "d": [0, 0, 2, 3],
        "e": [0, 0, 2, 3],
    }
    rows = {
        k: [
            {
                "ids_sha256": "p",
                "output_tokens": len(v),
                "output_sha256": str(v),
                "eos": False,
            }
        ]
        for k, v in list(samples.items())[:count]
    }
    pairs = {
        a + "_" + b: [q.split(samples[a], samples[b])] for a, b in combinations(rows, 2)
    }
    output = q.audit({"public": rows}, {"public": pairs})
    assert len(output) == count * (count - 1) // 2
    if count == 5:
        # Only the later triples involve d and e, whose outputs are identical.
        pairs["b_e"] = [2]
        with pytest.raises(ValueError, match="prefix"):
            q.audit({"public": rows}, {"public": pairs})
    if count == 2:
        assert output[0]["first"] == 4
        pairs["a_b"] = [5]
        with pytest.raises(ValueError, match="first difference"):
            q.audit({"public": rows}, {"public": pairs})


def test_grade_buckets():
    def response(a):
        return [
            {"ids_sha256": str(i), "output_sha256": x, "correct": x.isupper()}
            for i, x in enumerate(a)
        ]

    answers = {"a": response("AabCde"), "b": response("AAcdEf")}
    pos = {"a_b": [0, 1, 2, 64, 65, 101]}
    rows = q.changes(answers, pos)
    assert [r["questions"] for r in rows] == [1, 1, 2, 2, 6]
    assert [r["wrong_to_correct"] for r in rows] == [0, 1, 0, 1, 2]
    assert [r["correct_to_wrong"] for r in rows] == [0, 0, 1, 0, 1]
    assert rows[-1]["same_grade"] == 3
    pos["a_b"][1] = 0
    with pytest.raises(ValueError, match="decisions"):
        q.changes(answers, pos)


def test_record_location(tmp_path):
    assert q.profiles(tmp_path, "bloomery-df", True) == (tmp_path / "bloomery", "df")
    assert q.profiles(tmp_path, "mtp", False) == (tmp_path, "mtp")
