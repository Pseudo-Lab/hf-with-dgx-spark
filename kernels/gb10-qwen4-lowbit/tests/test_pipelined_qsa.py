"""Reject fallback, corpus overlap, stale layer data and changed proof records."""

from copy import deepcopy

import pytest

import pipelined_qsa_check as check


def test_disjoint():
    spans = [(50100, 8192), (135500, 30720)]
    spans.extend((start, int(k)) for k, (start, _, _) in check.PROMPTS.items())
    end = 0
    for start, n in sorted(spans):
        assert end <= start
        end = start + n
    assert len(check.PROMPTS) == 5
    assert {k for k in check.PROMPTS if int(k) % 128} == {"8185", "30713"}


def fixture():
    ops = {}
    for i in check.LAYERS:
        ops[str(i)] = {
            "bits": dict.fromkeys(("A", "B", "sdpa"), "1" * 64),
            "operands": dict.fromkeys(("query", "key", "value", "mask"), f"{i:064x}"),
            "elements": 4096 * 4096,
            "ms": [1.0] * len(check.MICRO),
            "order": check.MICRO,
        }
    runs = []
    for arm in check.ORDER:
        runs.append(
            {
                "arm": arm,
                "scan": {"delta_scan": 30},
                "qsa": {"attend_prefetch": 10} if arm == "B" else {},
                "case": "4096",
                "proof": {"test": 11},
                "reuse": None,
                "first_ns": 9 if arm == "B" else 10,
                "total_ns": 12,
                "peak": 21,
            }
        )
    return {"operators": ops, "runs": runs, "input": check.scans.INPUTS["4096"]}


@pytest.mark.parametrize(
    "field,bad",
    [
        ("arm", "A"),
        ("case", "8185"),
        ("qsa", {}),
        ("qsa", {"attend_prefetch": 9}),
        ("scan", {}),
        ("first_ns", 0),
        ("total_ns", 7),
        ("peak", -1),
        ("proof", {"test": 12}),
        ("reuse", {}),
    ],
)
def test_execution(monkeypatch, field, bad):
    monkeypatch.setattr(check.prior, "proof", lambda p, n: 11)
    data = fixture()
    expected = {"input": list(data["input"]), "proof": {"test": 11}}
    result = check.trial("4096", data, expected)
    assert result["first_ms"]["wins"] == 6 and result["wall_ms"]["wins"] == 0
    data["runs"][1][field] = bad
    with pytest.raises(ValueError):
        check.trial("4096", data, expected)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("bits", {}),
        ("operands", {"query": "a" * 64}),
        ("elements", 0),
        ("ms", [1.0]),
        ("order", "BA"),
        ("bits", {"A": "1" * 64, "B": "1" * 64, "sdpa": "2" * 64}),
    ],
)
def test_measured_operator(field, bad):
    data = fixture()["operators"]["3"]
    check.operator(4096, data)
    data[field] = bad
    with pytest.raises(ValueError):
        check.operator(4096, data)


def test_duplicate_layers(monkeypatch):
    monkeypatch.setattr(check.prior, "proof", lambda p, n: 11)
    data = fixture()
    expected = {"input": list(data["input"]), "proof": {"test": 11}}
    data["operators"]["39"] = deepcopy(data["operators"]["3"])
    with pytest.raises(ValueError, match="Duplicate"):
        check.trial("4096", data, expected)
