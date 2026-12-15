"""Exercise the 12/16-request comparisons and changed output checks on CPU."""

import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joint_check as check


@pytest.mark.parametrize("epoch", [0, 1])
@pytest.mark.parametrize("width", check.WIDTHS)
def test_each_order_has_equal_work(epoch, width):
    groups = check.groups(epoch, width)
    assert all(len(set(group)) == len(group) == width for group in groups)
    assert Counter(x for group in groups for x in group) == dict.fromkeys(range(24), 2)


def example(monkeypatch):
    monkeypatch.setattr(check.batch, "audit_native", lambda *a, **kw: 17)
    monkeypatch.setattr(check.batch, "header", lambda *a, **kw: None)
    native = {
        "verified": "a" * 64,
        "fixed": [{"output_sha256": str(i)} for i in range(24)],
    }
    answers = [{"tokens": 3}] * 24
    prior = {"profile": "lossless-plus", "model_bytes": 86_782_441_336, "weights": {}}
    data = {
        "profile": prior["profile"],
        "weights": {},
        "reference_sha256": native["verified"],
        "runs": [],
    }
    count = check.experts.QKV_WEIGHTS
    for i, key in enumerate(check.ORDER):
        active = key == "B"
        qkv = {
            "matrices": 30,
            "bits": 11 if active else 12,
            "bytes": count * (46 if active else 49) // 32,
            "side": 0,
        }
        gate = {
            "tables": 50 if active else 0,
            "bytes": check.experts.GATE_WEIGHTS * 23 // 16 if active else 0,
            "side": 0,
        }
        storage = check.experts.footprint(True, prior["model_bytes"])
        storage["total"] += qkv["bytes"] - count * 49 // 32
        run = {
            "run": i,
            "method": key,
            "gate_kv": gate,
            "qkv": qkv,
            "storage": storage,
            "head_bytes": check.experts.GROUPED_INDEX,
            "prefill_bytes": check.experts.greedy.RESIDENT,
            "peak_bytes": 100_000_000_000,
            "capacity": 2048,
            "draft": False,
            "capture_s": 1.0,
            "results": {},
        }
        for w in check.WIDTHS:
            run["results"][str(w)] = {
                "full": check.ev.fingerprint(native["fixed"] * 2),
                "natural": check.ev.fingerprint(answers),
                "guards": 6,
                "screened": 48 * 63,
                "setup_s": 1.0,
                "timed": [
                    {
                        "requests": indices,
                        "count": 64,
                        "ttft_ms": 1.0,
                        "decode_ms": 0.5 if active else 1.0,
                        "total_ms": 1.5 if active else 2.0,
                        "output_sha256": [str(x) for x in indices],
                    }
                    for indices in check.groups(i // 2, w)
                ],
            }
        data["runs"].append(run)
    return [data, native, {"profile": "reference"}, prior, [], answers]


def test_joint_counts_and_duplicate_work(monkeypatch):
    values = example(monkeypatch)
    summary = check.validate(*values, git=False)
    assert summary["timed_requests"] == 384
    assert summary["fixed_logits"] == 384 * 64 * 248320
    assert summary["natural_logits"] == 384 * 3 * 248320
    assert summary["widths"]["16"]["decode_tok_s_ratio"] == 2.0
    assert summary["widths"]["12"]["wall_tok_s_ratio"] == pytest.approx(4 / 3)
    for field, value in (
        ("gate_kv", {"tables": 0, "side": 0, "bytes": 0}),
        ("method", "A"),
        ("run", False),
        ("draft", True),
        ("capacity", 4096),
        ("head_bytes", 0),
    ):
        change = deepcopy(values)
        change[0]["runs"][1][field] = value
        with pytest.raises(ValueError):
            check.validate(*change, git=False)


@pytest.mark.parametrize(
    "key",
    [
        "full",
        "natural",
        "setup_s",
        "screened",
        "guards",
        "requests",
        "output_sha256",
        "decode_ms",
        "total_ms",
        "count",
    ],
)
def test_reject_mutation(monkeypatch, key):
    values = example(monkeypatch)
    case = values[0]["runs"][3]["results"]["16"]
    if key in case:
        case[key] = 0
    elif key in ("requests", "output_sha256"):
        case["timed"][-1][key].reverse()
    else:
        case["timed"][-1][key] = 0
    with pytest.raises(ValueError):
        check.validate(*values, git=False)
