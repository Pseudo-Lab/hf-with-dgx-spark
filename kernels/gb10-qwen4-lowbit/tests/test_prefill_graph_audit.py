"""Fail closed on stale prefill results, changed prompts or timing order."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prefill_graph_check as study


def sample():
    n = 256
    sizes = {
        "conv": (32, 1056770),
        "recurrent": (30, 15728640),
        "length": (30, 30),
        "keys": (10, 5120 * n),
        "values": (10, 5120 * n),
        "groups": (10, 1280 * 64),
        "tail": (10, 10240),
    }
    cache = {
        k: {"tensors": c, "elements": s, "sha256": "f" * 64}
        for k, (c, s) in sizes.items()
    }
    gold = [{"cache": cache, "logits": s * 64, "features": s * 64} for s in "abc"]
    return {
        "device_jobs": 40,
        "allocated_delta": 48,
        "prepare_ns": 12300000,
        "ordinary": {"equations": 90, "solve": 90},
        "preflight": {"equations": 150, "solve": 150},
        "ids": [s * 64 for s in "123"],
        "eager": gold,
        "replays": [gold[i] for i in (2, 0, 1, 2, 1, 0)],
        "samples": [
            [
                j,
                arm,
                2000000 if arm == "eager" else 1000000,
                study.ev.fingerprint(gold[j]),
            ]
            for j, arm in study.SCHEDULE
        ],
    }


def test_amortize():
    row = sample()
    out = study.validate_width(256, row)
    assert out["ratio"] == 2 and out["amortized_requests"] == 13 and out["faster"] == 6
    for clock in row["samples"]:
        clock[2] = 1000000
    assert study.validate_width(256, row)["amortized_requests"] is None


@pytest.mark.parametrize(
    "which", ["stale", "ids", "counts", "calls", "size", "swap", "clock"]
)
def test_reject(which):
    row = sample()
    match which:
        case "stale":
            row["replays"][-1] = row["eager"][2]
        case "ids":
            row["ids"][0] = row["ids"][1]
        case "counts":
            row["device_jobs"] = 39
        case "calls":
            row["preflight"]["solve"] -= 1
        case "size":
            row["eager"][0]["cache"]["tail"]["elements"] -= 1
        case "swap":
            row["samples"][:2] = row["samples"][:2][::-1]
        case "clock":
            row["samples"][0][2] = True
    with pytest.raises(ValueError):
        study.validate_width(256, row)
