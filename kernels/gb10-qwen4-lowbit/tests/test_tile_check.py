"""Check unequal-work and tampered negative controls without a model."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tile_check as t


def case():
    n = 4096
    record = {
        "n": n,
        "shape": [1, n, 16, 256],
        "inputs": {k: "0" * 64 for k in ("q", "k", "v", "selected")},
        "measurements": {},
    }
    for method in t.METHODS:
        incorrect = method == "truncated"
        record["measurements"][method] = {
            "digest": ("2" if incorrect else "1") * 64,
            "changed": 3 if incorrect else 0,
            "ms": [
                (j + 1) * (2 if method == "expanded" else 1) for j in range(t.ROUNDS)
            ],
            "extra_bytes": n * 2 * 16 * 256,
        }
    return record


def test_ratios():
    rows = t.ratios(case())
    assert len(rows) == len(t.METHODS)
    assert rows[0][5] == 1 and rows[1][5] == 2
    assert rows[2][3] == 3
    assert rows[-1][-1] == 32


@pytest.mark.parametrize(
    "method,edit",
    (
        ("1024", {"changed": 1, "digest": "3" * 64}),
        ("truncated", {"changed": 0}),
        ("truncated", {"changed": True}),
        ("expanded", {"changed": 1}),
        ("2048", {"ms": [2] * 5}),
        ("256", {"ms": [float("inf")] * t.ROUNDS}),
        ("shared", {"digest": "4" * 64}),
        ("shared", {"extra_bytes": 0}),
    ),
)
def test_fail_closed(method, edit):
    rec = case()
    rec["measurements"][method].update(edit)
    with pytest.raises(ValueError):
        t.ratios(rec)


def operands():
    n = t.LENGTHS[0]
    args = {k: "0" * 64 for k in t.SCAN_INPUTS}

    def run(x):
        return {
            "ms": [x] * t.PHASE_ROUNDS,
            "extra_bytes": 32 * 1024 * 1024,
            "outputs": {"out": "1" * 64, "state": "2" * 64},
        }

    return {
        "n": n,
        "operator": "scan",
        "inputs": args,
        "runs": {"prior": run(4.0), "fused": run(3.0)},
    }


def test_persistent_state_is_part_of_the_result():
    pair = operands()
    stats = t.phase_rows(pair)
    assert stats[5] == 1.33333 and stats[8] == t.PHASE_ROUNDS
    pair["runs"]["fused"]["outputs"]["state"] = "3" * 64
    with pytest.raises(ValueError):
        t.phase_rows(pair)


@pytest.mark.parametrize("key", ["ms", "inputs", "operator", "extra_bytes", "outputs"])
def test_incomplete_prefill_sample(key):
    pair = operands()
    row = pair["runs"]["fused"]
    if key == "ms":
        row[key].pop()
    elif key == "inputs":
        pair[key].pop("intra")
    elif key == "extra_bytes":
        row[key] = 0
    elif key == "operator":
        pair[key] = "index"
    else:
        row[key].pop("out")
    with pytest.raises(ValueError):
        t.phase_rows(pair)
