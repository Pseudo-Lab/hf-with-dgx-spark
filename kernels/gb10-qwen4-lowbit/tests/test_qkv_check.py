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
