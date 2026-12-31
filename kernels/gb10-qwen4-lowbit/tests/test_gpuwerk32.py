"""Reference-preserving negative tests for the public 32-slot evaluation."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpuwerk32_check as c


def pair():
    events = []
    for j in range(64):
        step = j // 32
        start = 10 + j + 700 * step
        events.append(
            {
                "start_ns": start,
                "first_ns": 80 + step * 700,
                "last_ns": 600 + step * 700,
                "tokens": c.LIMIT,
                "slot": j % 32,
                "first_step": step * 511,
                "last_step": (step + 1) * 511,
                "output": f"{j:064x}",
            }
        )
    gold = [{"tokens": c.LIMIT, "output": row["output"]} for row in events]
    return events, gold


def test_valid_and_invalid():
    events, gold = pair()
    schedule = c.timeline(events, gold, 1400)
    assert schedule[0] == (0, 0, 511) and schedule[-1] == (31, 511, 1022)
    with pytest.raises(ValueError):
        c.timeline(events[:-1], gold[:-1], 1400)
    with pytest.raises(ValueError):
        c.timeline(events, gold, 1211)


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("slot", 0),
        ("first_step", 512),
        ("last_step", 1021),
        ("first_ns", 6),
        ("last_ns", 1401),
        ("tokens", 3),
        ("output", "0" * 64),
        ("start_ns", 599),
    ],
)
def test_invalid_boundary(field, change):
    events, gold = pair()
    events[-1][field] = change
    with pytest.raises(ValueError):
        c.timeline(events, gold, 1400)


def test_order():
    assert len(c.launches()) == 40 * 8 + 2
    assert c.launches()[3 * 8 + 2 : 3 * 8 + 4] == [
        "panel_i8_2048_32",
        "panel_i8_4096_32",
    ]
    assert c.launches()[2:4] == ["z_panel_i8_2048_32", "panel_i8_4096_32"]
    assert sum(x.startswith("z_") for x in c.launches()) == 30


def test_eos_and_missing_proof():
    sample = {"length": 80}
    proof = {
        "tokens": 511,
        "eos": False,
        "logits": "1" * 64,
        "output": "2" * 64,
        "cache": {},
    }
    with pytest.raises(ValueError, match="greedy"):
        c.audit_proof(sample, proof)
    proof["eos"] = True
    with pytest.raises(ValueError, match="Incomplete cache"):
        c.audit_proof(sample, proof)
    trial = {"serial": [proof] * 64, "verified": copy.deepcopy([proof] * 64)}
    trial["verified"][0]["output"] = "3" * 64
    with pytest.raises(ValueError, match="bits"):
        c.audit_run(trial, [sample] * 64)
