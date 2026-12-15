"""Exercise the QKV checker against the previously pinned real tensors."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qkv_check as check


def record(monkeypatch):
    monkeypatch.setattr(check.retrieval_check, "provenance", lambda *a, **kw: None)
    grid = check.grid
    # Synthesized times test the offline arithmetic only.
    first = check.ev.read(grid.OUT / "rows.json")["groups"][0]
    return {
        "layers": list(grid.LAYERS),
        "rounds": grid.ROUNDS,
        "repeats": grid.REPEATS,
        "source": first["source"],
        "restored": dict.fromkeys(check.PATHS, first["restored"]),
        "warps": check.WARPS,
        "storage": {
            "prior": first["bytes"],
            "rust": len(grid.LAYERS) * 8192 * 2048 * 23 // 16,
        },
        "cases": [
            {
                **case,
                "runs": {
                    name: {"ms": [ms] * grid.ROUNDS, "output": case["control"]}
                    for name, ms in (("prior", 2.0), ("rust", 1.0))
                },
            }
            for case in first["cases"]
        ],
    }


def test_qkv_paired_timing(monkeypatch):
    sample = record(monkeypatch)
    rows = check.report(sample, {}, git=False).splitlines()
    assert len(rows) == 17
    assert rows[1].endswith(",62.5,31.25,2.0,2.0,2.0,12")
    for key in ("source", "warps", "cases", "layers"):
        with pytest.raises(ValueError):
            check.report(sample | {key: []}, {}, git=False)
    sample["storage"]["rust"] += 1
    with pytest.raises(ValueError):
        check.report(sample, {}, git=False)


@pytest.mark.parametrize("key", ["output", "ms"])
def test_qkv_stale_run(monkeypatch, key):
    sample = record(monkeypatch)
    sample["cases"][-1]["runs"]["rust"][key] = []
    with pytest.raises(ValueError):
        check.report(sample, {}, git=False)


def vector_record(monkeypatch):
    sample = record(monkeypatch)
    sample.update(
        pair_ptx=check.PAIR_PTX,
        order=[list(x) for x in check.ORDERS],
        vector_widths=list(check.VECTOR),
        warps=check.TUNED,
    )
    for k in ("storage", "restored"):
        sample[k]["pairs"] = sample[k]["rust"]
    for case in sample["cases"]:
        case["runs"]["pairs"] = {
            "output": case["control"],
            "ms": [1.5] * check.grid.ROUNDS,
        }
    return sample


def test_triple_timing(monkeypatch):
    sample = vector_record(monkeypatch)
    rows = check.report(sample, {}, git=False).splitlines()
    assert len(rows) == 17
    assert all(row.endswith(",46.875,1.5,1.5,1.5,12") for row in rows[1:])
    assert rows[13].startswith("13,14,")


@pytest.mark.parametrize(
    "key",
    [
        "pair_ptx",
        "order",
        "vector_widths",
        "warps",
        "restored",
        "storage",
        "ms",
        "output",
    ],
)
def test_vector_rejects_wrong_controls(monkeypatch, key):
    sample = vector_record(monkeypatch)
    if key in ("storage", "restored"):
        sample[key]["pairs"] = 0
    elif key in ("ms", "output"):
        sample["cases"][-1]["runs"]["pairs"][key] = []
    else:
        sample[key] = []
    with pytest.raises(ValueError):
        check.report(sample, {}, git=False)
