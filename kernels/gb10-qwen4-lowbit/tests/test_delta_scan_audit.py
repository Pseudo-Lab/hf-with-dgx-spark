"""The scan comparison must fail on silent fallbacks and altered evidence."""

from copy import deepcopy

import pytest

import delta_scan_check as check


def test_lengths_do_not_overlap():
    end = 0
    for start, n in sorted((spec[0], int(k)) for k, spec in check.INPUTS.items()):
        assert start >= end and 256 <= n <= 32768 - check.rows.STEPS + 1
        end = start + n


def test_pairs():
    result = check.pairs([20, 10, 12, 18], "ABBA", 2)
    assert result == {
        "A": 9.5,
        "B": 5.5,
        "ratio": 19 / 11,
        "wins": 2,
        "deltas": [5, 3],
        "sums": [19, 11],
    }
    for start in range(0, len(check.ORDER), 4):
        assert check.ORDER[start : start + 4] in {"ABBA", "BAAB"}


@pytest.mark.parametrize("bad", [None, -1, 0, True, float("nan"), float("inf")])
def test_invalid_elapsed(bad):
    with pytest.raises(ValueError):
        check.pairs([2, bad], "AB", 1)


def sample():
    digests = ["0" * 64, "a" * 64]
    return {
        "length": 256,
        "order": check.MICRO,
        "batch": 16,
        "elements": [256 * 4096, 524288],
        "calls": {"delta_scan": 16},
        "digests": {k: digests.copy() for k in ("triton", "loop", "rust")},
        "elapsed_ms": [16 if k == "A" else 8 for k in check.MICRO],
    }


@pytest.mark.parametrize(
    "name", ["calls", "order", "batch", "elapsed_ms", "elements", "length"]
)
def test_kernel(name):
    row = sample()
    r = check.operator(256, row)
    assert r["A"] == 1000 and r["B"] == 500 and r["wins"] == 16
    row[name] = 1 if name in ("batch", "length") else []
    with pytest.raises(ValueError):
        check.operator(256, row)


@pytest.mark.parametrize("key", ["triton", "loop", "rust"])
def test_outputs(key):
    row = sample()
    row["digests"][key][1] = "b" * 64
    with pytest.raises(ValueError):
        check.operator(256, row)


def trace():
    return [
        {
            "arm": arm,
            "case": "1025",
            "first_ns": 400 if arm == "A" else 395,
            "total_ns": 950,
            "peak": 40,
            "reuse": None,
            "proof": {"trace": 123},
            "calls": {"delta_scan": 30} if arm == "B" else {},
        }
        for arm in check.ORDER
    ]


@pytest.mark.parametrize(
    "key,value",
    [
        ("arm", "A"),
        ("proof", {}),
        ("case", "1024"),
        ("reuse", {}),
        ("calls", {}),
        ("calls", {"delta_scan": 29}),
        ("calls", {"delta_scan": 31}),
        ("first_ns", 951),
        ("total_ns", 0),
        ("peak", -1),
    ],
)
def test_reject_wrong_dispatch(monkeypatch, key, value):
    monkeypatch.setattr(check.rows, "proof", lambda p, n: 32)
    runs = trace()
    r = check.trial(1025, runs)
    assert r["first_ms"]["wins"] == 8 and r["wall_ms"]["wins"] == 0
    runs[1][key] = value
    with pytest.raises(ValueError):
        check.trial(1025, runs)


def test_native():
    d = {
        "profile": "lossless-plus",
        "build": "one",
        "cases": {k: {"input": v, "runs": trace()} for k, v in check.INPUTS.items()},
    }
    ref = {
        "profile": "reference",
        "build": "one",
        "cases": {
            k: {"input": v, "proof": {"trace": 123}} for k, v in check.INPUTS.items()
        },
    }
    check.compare(d, ref)
    bad = deepcopy(d)
    bad["cases"]["30720"]["runs"][-1]["proof"] = {"trace": 124}
    with pytest.raises(ValueError):
        check.compare(bad, ref)
    ref["build"] = "two"
    with pytest.raises(ValueError):
        check.compare(d, ref)
