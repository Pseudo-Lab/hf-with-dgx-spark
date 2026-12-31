"""Reject a wrong arm, trace, intermediate, timer, layout or proof."""

from itertools import pairwise

import pytest

import fused_delta_check as check


def test_disjoint():
    spans = sorted(
        [(50100, 8192), (135500, 30720)]
        + [(start, int(k)) for k, (start, _, _) in check.PROMPTS.items()]
    )
    for (i, n), (j, _) in pairwise(spans):
        assert i + n <= j
    assert len(check.PROMPTS) == 6
    assert check.calls("B", 1025)["qsa"] == {}
    assert check.calls("B", 30713)["qsa"] == {"attend_prefetch": 10}


def fixture():
    ops = {
        str(i): {
            "operands": dict.fromkeys(("q", "k", "v", "g", "beta"), f"{i:064x}"),
            "elements": check.sizes(1025),
            "runs": {"fused_delta_prepare": 8},
            "exact": [True] * 5,
            "ms": [1.0] * len(check.MICRO),
            "order": check.MICRO,
        }
        for i in check.LAYERS
    }
    rows = [
        {
            "arm": a,
            "case": "1025",
            "calls": check.calls(a, 1025),
            "reuse": None,
            "proof": {"test": 11},
            "first_ns": {"T": 14, "A": 12, "B": 10}[a],
            "total_ns": 16,
            "peak": 22,
        }
        for a in check.ORDER
    ]
    return {"input": check.scans.INPUTS["1025"], "operators": ops, "runs": rows}


@pytest.mark.parametrize(
    "field,bad",
    [
        ("arm", "T"),
        ("case", "30713"),
        ("calls", {}),
        ("calls", check.calls("A", 1025)),
        ("calls", check.calls("B", 30720)),
        ("first_ns", 0),
        ("total_ns", 9),
        ("peak", 0),
        ("proof", {"test": 13}),
        ("reuse", {}),
    ],
)
def test_trial(monkeypatch, field, bad):
    monkeypatch.setattr(check.prior, "proof", lambda p, n: 11)
    data = fixture()
    ref = {"input": list(data["input"]), "proof": {"test": 11}}
    result = check.trial("1025", data, ref)
    assert result["increment"]["first_ms"]["ratio"] == pytest.approx(1.2)
    assert result["stack"]["first_ms"]["ratio"] == pytest.approx(1.4)
    assert result["increment"]["first_ms"]["wins"] == 4
    assert result["stack"]["wall_ms"]["wins"] == 0
    data["runs"][2][field] = bad
    with pytest.raises(ValueError):
        check.trial("1025", data, ref)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("operands", {}),
        ("elements", check.sizes(256)),
        ("runs", {"fused_delta_prepare": 7}),
        ("ms", [1.0]),
        ("order", "BA"),
        ("exact", [True] * 4 + [False]),
        ("exact", [1] * 5),
    ],
)
def test_operator(field, bad):
    op = fixture()["operators"]["38"]
    check.operator(1025, op)
    op[field] = bad
    with pytest.raises(ValueError):
        check.operator(1025, op)
