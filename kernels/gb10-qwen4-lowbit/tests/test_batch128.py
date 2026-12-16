"""The wider run must account for distinct prompts, queued calls and useful IDs."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import batch128_check as check


def test_fresh_half_and_reversal():
    ids = check.selected()
    assert len(set(ids)) == 128
    assert ids[:64] == check.many.selected()
    assert not set(ids[:64]).intersection(ids[64:])
    assert min(ids) == 0 and max(ids) < 450
    assert len({(j - 250) // 2 for j in ids if j >= 250}) == 64
    assert sum(j < 250 for j in ids) == 64
    assert [len(check.groups(i)) for i in range(4)] == [2, 1, 1, 2]
    for step in range(4):
        flat = [i for group in check.groups(step) for i in group]
        assert flat == list(range(128))[:: 1 if step < 2 else -1]
    for invalid in (-1, 4, True, 1.0):
        with pytest.raises(ValueError):
            check.groups(invalid)


def fake(step):
    fixed = [{"output_sha256": str(i), "prompt": 99} for i in range(128)]
    parts = check.groups(step)
    order = [i for group in parts for i in group]
    calls = [
        {
            "requests": g,
            "count": 64,
            "output_sha256": list(map(str, g)),
            "ttft_ms": 20.0,
            "total_ms": 99.0,
            "decode_ms": 78.0,
        }
        for g in parts
    ]
    row = {
        "step": step,
        "width": len(parts[0]),
        "combined": True,
        "prefill": 8,
        "screened": 8064,
        "groups": [[8] * (len(g) // 8) for g in parts],
        "plans": 640,
        "routed": 640,
        "full": check.ev.fingerprint([fixed[i] for i in order]),
        "peak_bytes": 200,
        "reserved_bytes": 250,
        "setup_s": 1.0,
        "timed": calls,
    }
    return row, fixed


@pytest.mark.parametrize("step", range(4))
def test_arrival_and_counts(step):
    row, fixed = fake(step)
    check.check_row(row, fixed, step, 100)
    rates = check.rates([row], row["width"])
    # At width 64 the first batch blocks the second batch for 99 ms.
    delay = 49.5 if row["width"] == 64 else 0.0
    assert rates["submitted_first_ms"] == 20 + delay
    assert rates["submitted_last_ms"] == 99 + delay
    assert rates["wall_tok_s"] == 1000 * 8192 / (99 * len(row["timed"]))
    assert rates["slot_tok_s"] == 1000 * 63 / 78
    for k, bad in [
        ("combined", 1),
        ("width", 32),
        ("step", step + 1),
        ("plans", 639),
        ("screened", 8063),
        ("groups", []),
        ("full", "x"),
        ("reserved_bytes", 199),
    ]:
        with pytest.raises(ValueError):
            check.check_row({**row, k: bad}, fixed, step, 100)
    for key in ["requests", "output_sha256"]:
        broken = deepcopy(row)
        broken["timed"][0][key].reverse()
        with pytest.raises(ValueError):
            check.check_row(broken, fixed, step, 100)
