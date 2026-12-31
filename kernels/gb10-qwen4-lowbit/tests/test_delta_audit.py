"""Reject partial DeltaNet captures and unpaired timing evidence."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import delta_check as check


def test_captures():
    ple = ["ple_grams", "ple_residual"]
    both = (ple + ["delta_ab"] * 30) * 23
    check.histories(ple * 23, "triton")
    check.histories(both, "rust")
    for trace in (both[:-1], both * 2, both[1:], both[::-1], ple * 23):
        with pytest.raises(ValueError, match="capture"):
            check.histories(trace, "rust")
    with pytest.raises(ValueError, match="capture"):
        check.histories(both, "triton")


def test_probe():
    a, b = ({arm: s * 64 for arm in ("torch", *check.ARMS)} for s in ("a", "b"))
    clocks = [[arm, 90.0 if arm == "triton" else 45.0] for arm in check.CLOCKS]
    valid = {"first": a, "changed": b, "times_us": clocks}
    assert check.probe(8, valid) == {
        "width": 8,
        "triton_us": 3.0,
        "rust_us": 1.5,
        "ratio": 2.0,
    }
    for invalid in (
        {"changed": a},
        {"changed": dict(b, rust="c" * 64)},
        {"times_us": clocks[1:]},
        {"times_us": clocks[:-1] + [["triton", float("nan")]]},
    ):
        with pytest.raises(ValueError):
            check.probe(8, {**valid, **invalid})
