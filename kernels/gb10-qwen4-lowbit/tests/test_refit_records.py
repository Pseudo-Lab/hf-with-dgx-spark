"""Tamper tests for the W3 pair refit, without a private checkpoint."""

import pytest

import study
import w3_refit_check as checker


def records():
    before = {"stripped": {"source": "a" * 64, "bytes": 3019898880}}
    rows = [
        {
            "layer": i,
            "part": p,
            "scale": 80,
            "column": 18,
            "bias": 2,
            "values_changed": 20000,
            "violations": 0,
            "weighted_before": 100.0,
            "weighted_after": 98.0,
            "plain_before": 100.0,
            "plain_after": 99.0,
            "weighted_improved": 256,
            "plain_improved": 255,
            "max_plain_ratio": 1.0,
            "max_weighted_ratio": 0.999,
            "seconds": 1.0,
        }
        for i in range(40)
        for p in ("up", "down")
    ]
    return dict(
        before,
        refit={
            "source": "a" * 64,
            "rows": rows,
            "verified": checker.ev.fingerprint(rows),
        },
    ), before


def test_weight_only_source():
    data, before = records()
    out = checker.refit(data, before)
    assert out["all"]["experts"] == 40 * 2 * 256
    assert out["all"]["weighted_delta_pct"] == pytest.approx(-2)
    assert study._from_h16("refit-w3", True) is study.refit_w3
    with pytest.raises(ValueError):
        study._from_h16("refit-w3", False)


@pytest.mark.parametrize(
    "key,value",
    [
        ("max_plain_ratio", 1.001),
        ("max_weighted_ratio", 1.0),
        ("max_weighted_ratio", 0.91),
        ("violations", 1),
        ("weighted_improved", 1),
        ("layer", True),
        ("scale", -1),
        ("bias", 2049),
        ("column", 256 * 512 + 1),
        ("values_changed", True),
        ("seconds", float("inf")),
        ("part", "up"),
        ("weighted_after", 100.01),
    ],
)
def test_reports_reject_one_bad_matrix(key, value):
    d, before = records()
    ref = d["refit"]
    ref["rows"][-1][key] = value
    with pytest.raises(ValueError):
        ref["verified"] = checker.ev.fingerprint(ref["rows"])
        checker.refit(d, before)


@pytest.mark.parametrize("flag", [1, None, True])
def test_invalid_w3_fit_plan(kernel, monkeypatch, flag):
    import torch

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(ValueError, match="Pair refit"):
        kernel.load_quantized(".", bits=3, ple_bits=3, fit_pairs=flag)
