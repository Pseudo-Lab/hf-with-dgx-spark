from itertools import product

import pytest

import expert_effects as check


def test_exact_cluster_signs():
    for n in range(5):
        for x in product(range(-2, 3), repeat=n):
            changes = [
                abs(sum(u * v for u, v in zip(x, sign, strict=True))) >= abs(sum(x))
                for sign in product((-1, 1), repeat=n)
            ]
            assert check.sign_test(x) == sum(changes) / len(changes)
    for bad in ((3,), (-3,), (1.0,), (True,)):
        with pytest.raises(ValueError, match="counts"):
            check.sign_test(bad)


def test_same_translation_pair():
    before = [
        {"task": "kmmlu", "subject": s, "row": i, "correct": True, "length": 1}
        for s, c in check.holdout.COUNTS.items()
        for i in range(c)
    ]
    before += [
        {"task": task, "subject": "", "row": i, "correct": task == "en", "length": 2}
        for task in ("ko", "en")
        for i in range(100)
    ]
    after = [dict(r, correct=r["task"] != "en") for r in before]
    group = {
        "reference": before,
        "channel4": before,
        "expert4": after,
        "expert35": after,
    }
    for x in check.clustered(group, repeats=32):
        assert x["cluster_changes"] == [0, 0, 350, 0, 0]
        assert x["correct"] == [350, 350]
        assert x["p_clustered"] == x["p_holm"] == 1
        assert x["delta_interval_pp"] == [0, 0] and x["cost_interval"] == [1, 1]
    with pytest.raises(ValueError, match="translation"):
        check.clustered({**group, "expert4": after[:-1]}, repeats=1)
    after[250]["correct"] = False
    results = check.clustered(group, repeats=32)
    assert results[0]["cluster_changes"] == [0, 1, 349, 0, 0]
    assert results[0]["correct"] == [350, 349]
    assert results[-1]["correct"] == [349, 349]


def test_modified_timing():
    with pytest.raises(ValueError, match="schedule"):
        check.timing({"runs": [{"tokens": 1}]}, {"runs": [{"tokens": 2}]})
