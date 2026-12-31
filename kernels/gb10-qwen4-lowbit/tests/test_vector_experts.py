"""Protocol checks for measured CUDA event intervals without GPU execution."""

import copy

import pytest

import vector_experts_check as v


def example(d):
    return {
        "reference": "a" * 64,
        "order": v.order(1, d),
        "replays": v.replays(d),
        "runs": {
            key: {"output": "a" * 64, "ms": [(2.0 - i) * v.replays(d) * 8] * v.ROUNDS}
            for i, key in enumerate(v.METHODS)
        },
    }


@pytest.mark.parametrize("d", range(9))
def test_shape_cost_and_order(d):
    r = example(d)
    assert v.timing(r, 1, d) == [2000.0, 1000.0, 2.0, 2.0, 2.0, v.ROUNDS]
    assert all(
        a == b[::-1] for a, b in zip(r["order"][::2], r["order"][1::2], strict=True)
    )
    assert v.order(1, d)[0] != v.order(0, d)[0]


@pytest.mark.parametrize("bad", [0.0, -1.0, True, 1, float("inf"), float("nan")])
def test_invalid(bad):
    r = example(8)
    r["runs"]["scalar"]["ms"][-1] = bad
    with pytest.raises(ValueError, match="time"):
        v.timing(r, 1, 8)


def test_changed_experiment():
    r = example(0)
    for key, value in (("order", v.order(0, 0)), ("replays", v.replays(8))):
        with pytest.raises(ValueError, match="ordering"):
            v.timing(dict(r, **{key: value}), 1, 0)
    for tag in v.METHODS:
        q = copy.deepcopy(r)
        q["runs"][tag]["output"] = "b" * 64
        with pytest.raises(ValueError, match="output"):
            v.timing(q, 1, 0)
