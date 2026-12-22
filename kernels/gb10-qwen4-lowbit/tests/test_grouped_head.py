"""Reject gaps in vocabulary scans without importing PyTorch."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import head_check as check


def record(d=5):
    result = {
        "width": d,
        "windows": (256 + d - 1) // d,
        "sweep_us": {"w4": [10.0, 22.0] * 6, "w5": [20.0, 11.0] * 6},
        "grouped": {},
    }
    for key, ties in (("native", 0), ("rounding", 200)):
        result[key] = {
            "tied_positions": ties,
            "logits_checked": 256 * check.ev.V,
            "argmax_checks": 512,
        }
        result["grouped"][key] = {
            **result[key],
            "peer_overflows": 0,
            "differences": {},
            "kept": [1] * 256,
        }
    return result


def test_paired_ratios():
    first = record(1)
    case = record()
    check.verify_grouped(case, first)
    # Alternating 2x and 0.5x. Use the paired ratios, not the ratio of medians.
    assert check.sweep_summary(case) == {
        "w5_us": 15.5,
        "w4_us": 16.0,
        "paired_percent": 25.0,
        "wins": 6,
    }


@pytest.mark.parametrize(
    "fault",
    [
        "windows",
        "drop",
        "zero",
        "count",
        "width",
        "different",
        "missing",
        "stop",
        "nan",
        "peer",
    ],
)
def test_grouped_rejects_edits(fault):
    earlier = record()
    case = copy.deepcopy(earlier)
    data = case["grouped"]["native"]
    if fault == "windows":
        case["windows"] -= 1
    elif fault == "drop":
        case["sweep_us"]["w4"].pop()
    elif fault == "zero":
        case["sweep_us"]["w5"][2] = 0
    elif fault == "count":
        data["kept"].pop()
    elif fault == "width":
        case["width"] = 8
    elif fault == "different":
        data["kept"][3] += 1
    elif fault == "missing":
        case["grouped"].pop("rounding")
    elif fault == "stop":
        data["argmax_checks"] = 256
    elif fault == "nan":
        case["sweep_us"]["w4"][0] = float("nan")
    elif fault == "peer":
        data["peer_overflows"] = 1
    with pytest.raises(ValueError):
        check.verify_grouped(case, earlier)
