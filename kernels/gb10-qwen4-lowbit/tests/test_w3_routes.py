"""Reject changed W3 captures, missing proofs and partial paired replays."""

from copy import deepcopy

import pytest

import w3_routes_check as check


@pytest.mark.parametrize("width", [8, 32])
def test_capture(width):
    a = check.layout(width, check.BASE)
    b = check.layout(width, check.TUNED)
    assert len(a) == len(b) == (80 if width == 8 else 322)
    assert sum(x != y for x, y in zip(a, b, strict=True)) == (40 if width == 8 else 80)
    assert [t.replace("w3_planar_", "w3_").replace("w3_up4", "w3_up") for t in b] == a
    for args in ((4, check.BASE), (width, "candidate")):
        with pytest.raises(ValueError):
            check.layout(*args)


@pytest.mark.parametrize("field", ["cache", "logits", "output", "tokens"])
def test_proof(field):
    rows = [
        {"output": "y", "tokens": 8, "cache": {"z": "a"}, "logits": "b"}
        for _ in range(8)
    ]
    schedule = [[i, 0, 7] for i in range(8)]
    sample = {"results": deepcopy(rows), "schedule": schedule}
    check.proof(rows, sample, 8)
    sample["results"][-1][field] = None
    with pytest.raises(ValueError):
        check.proof(rows, sample, 8)
    sample["results"] = deepcopy(rows)
    schedule[0][1] += 1
    with pytest.raises(ValueError):
        check.proof(rows, sample, 8)


def test_aggregate():
    runs = [
        {
            "layout": k,
            "waves": [{"ns": ns, "events": [{"first_ns": 42}, {"first_ns": 43}]}],
        }
        for k, ns in zip(check.ORDER, [120, 60, 80, 160], strict=True)
    ]
    v = check.summary(runs, 11)
    assert v["speedup"] == 2
    assert v["pairs"] == [2, 2]
    assert v["base"]["first_ms"] == 42 / 1e6
    with pytest.raises(ValueError):
        check.summary(runs[1:], 11)
    with pytest.raises(ValueError):
        check.summary(runs * 2, 11)
    runs[0], runs[1] = runs[1], runs[0]
    with pytest.raises(ValueError):
        check.summary(runs, 11)
