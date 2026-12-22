"""Exercise different winning seeds per half warp and verify experiment controls."""

import hashlib
import importlib
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence as ev
import ring_pairs_check as audit


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("panels", [1, 4, 129])
def test_two_paths_per_warp(gb10, bits, panels):
    # Unique integral levels are exact in BF16. A zero-cost path pins both
    # the symbols and its cyclic seed. Alternate the sign between panels.
    ring = importlib.import_module(gb10.__name__ + ".ring")
    n = 4 * panels
    mask = (1 << bits) - 1
    rows = torch.arange(n)
    seed = (rows * 13 + 7) & 15
    codes = (rows[:, None] * 3 + torch.arange(32) * 7) & mask
    codes[:, -2] = seed >> bits
    codes[:, -1] = seed & mask
    table = torch.arange(1, 1 + (16 << bits), dtype=torch.float32)
    scale = torch.where(torch.arange(panels) % 2 == 1, -1.0, 1.0)
    state = seed
    values = []
    for digit in codes.T:
        edge = (state << bits) | digit
        values.append(table[edge])
        state = edge & 15
    assert torch.equal(state, seed)
    x = torch.stack(values, 1) * scale.repeat_interleave(4)[:, None]
    prior = torch.ones_like(x)
    # A cost tie on every step must prefer seed zero and the lowest
    # predecessor, even when the other half warp has a unique winner.
    if panels > 4:
        prior[1::11] = 0
        codes[1::11] = 0
    args = (
        x.bfloat16().cuda(),
        torch.ones_like(x, device="cuda"),
        prior.cuda(),
        scale.cuda(),
        table.cuda(),
        bits,
    )
    reference = codes.byte().cuda()
    for paired in (False, True):
        assert torch.equal(ring.encode(*args, paired=paired), reference)


def fixtures():
    original = ev.read(audit.prior.OUT / "sample.json")["rows"]
    trials = []
    for row in original:
        scale, column, bias = row["stable_sha256"][1]
        baseline = row["timing"]
        record = {
            "symbols_sha256": baseline["symbols_sha256"]
            if baseline is not None
            else "e" * 64,
            "times_us": [
                [k, {"rust": 4, "pairs": 1, "t2": 2}.get(k, 3)] for k in audit.ORDER
            ],
            "pack_ns": [[k, 9 if k == "pairs" else 10] for k in audit.PACK_ORDER],
            "buffer_sha256": {
                "low": "f" * 64,
                "high": "e" * 64
                if row["bits"] == 3
                else hashlib.sha256(b"").hexdigest(),
                "bias": bias,
                "column": column,
                "scale": scale,
            },
        }
        trials.append(dict(row, timing=record))
    return trials, original


def test_paired_budget_and_summary():
    for i in range(len(audit.METHODS)):
        assert Counter(audit.ORDER[i :: len(audit.METHODS)]) == {
            k: 2 for k in audit.METHODS
        }
    assert Counter(audit.PACK_ORDER) == {"rust": 4, "pairs": 4}
    trials, original = fixtures()
    clocks = [audit.compare(a, b) for a, b in zip(trials, original, strict=True)]
    results = list(audit.aggregate(clocks))
    assert len(results) == 6
    assert all(
        r["vs_triton"] == 2 and r["vs_rust"] == 4 and r["pack_speedup"] == 10 / 9
        for r in results
    )
    assert sum(r["matrices"] for r in results if r["part"] == "both") == 160
    with pytest.raises(ValueError, match="Missing matrix"):
        list(audit.aggregate(clocks[1:]))


def test_changed_timers_and_outputs_rejected():
    rows, original = fixtures()
    for path, replacement in (
        (("timing", "pack_ns"), [["rust", 2]]),
        (("timing", "pack_ns", 0, 1), True),
        (("timing", "times_us", 1), ["pairs", 5]),
        (("timing", "times_us", 0, 1), float("nan")),
        (("timing", "buffer_sha256", "scale"), "0" * 64),
        (("timing", "buffer_sha256", "high"), "2" * 64),
        (("timing", "symbols_sha256"), "9" * 64),
        (("decoded_sha256",), ["b" * 64] * 2),
    ):
        row = deepcopy(rows[0])
        part = row
        for key in path[:-1]:
            part = part[key]
        part[path[-1]] = replacement
        with pytest.raises(ValueError):
            audit.compare(row, original[0])
