"""Offline limits for the grouped DFlash2 ablation. No model files required."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import block_check as audit


def data(method, profile):
    bits, binary = audit.METHODS[method]
    status = {"temperature_c": 51, "sm_mhz": 2000, "mem_mhz": 3300, "power_w": 50}
    return {
        "method": method,
        "block_bits": bits,
        "binary": binary,
        "draft_bytes": audit.size(bits, binary),
        "packed_layers": 20 if bits else 0,
        "prefill_bytes": 0,
        "index_bytes": 335728640 if profile == "lossless-plus" else 0,
        "draft_s": 1,
        "capture_s": 2,
        "draft_us": [3050.0] * audit.EVENTS,
        "before": status,
        "after": status,
    }


@pytest.mark.parametrize("profile", audit.PROFILES)
def test_order_and_bytes(profile):
    assert audit.ORDER == audit.ORDER[::-1]
    assert set(audit.ORDER) == set(audit.METHODS)
    assert all(audit.ORDER.count(key) == 2 for key in audit.METHODS)
    for kind, expected in zip(
        "ABCDE", (921430528, 523012608, 582609408, 861833728, 638355968), strict=True
    ):
        case = data(kind, profile)
        assert case["draft_bytes"] == expected
        audit.counts(case, profile)


@pytest.mark.parametrize(
    "changes",
    [
        {"block_bits": 8},
        {"block_bits": 4.0},
        {"binary": False},
        {"packed_layers": 19},
        {"draft_bytes": 0},
        {"index_bytes": 0},
        {"prefill_bytes": 1},
        {"after": {}},
        {"draft_us": [10.0]},
        {"draft_us": [float("nan")] * 12},
        {"capture_s": 0},
    ],
)
def test_unmatched_configuration(changes):
    with pytest.raises(ValueError):
        audit.counts(data("B", "lossless-plus") | changes, "lossless-plus")
