"""Detect re-signed but inconsistent draft rounding diagnostics on CPU."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence as ev
import rounding_check as check
import summarize


def sign(report):
    report.pop("verified", None)
    report["verified"] = ev.fingerprint(report)


def example():
    proof = {
        "verified": "a" * 64,
        "inputs": "b" * 64,
        "oracles": {"w1g128": "c" * 64, "w1g256": "d" * 64},
    }
    data = {
        "retrieval": proof["verified"],
        "inputs": proof["inputs"],
        "before": check.BEFORE,
        "ptx": [check.OLD, check.NEW],
        "script": summarize.digest(Path(check.__file__).read_bytes()),
        "variants": {},
    }
    for name, digest in proof["oracles"].items():
        data["variants"][name] = {
            "rows": 256,
            "columns": ev.V,
            "step_changes": 1,
            "int_changes": 1,
            "score_changes": 7,
            "top1_changes": 0,
            "top128_set_changes": 1,
            "changed_per_row": [7] + [0] * 255,
            "scores": [
                {"width": i, "old": "e" * 64, "new": digest} for i in range(1, 9)
            ],
        }
    sign(data)
    return data, proof


def test_rounding():
    data, proof = example()
    check.validate(data, proof, git=False)
    data["inputs"] = "e" * 64
    with pytest.raises(ValueError, match="Edited"):
        check.validate(data, proof, git=False)


@pytest.mark.parametrize(
    "bad",
    [
        {"top128_set_changes": 2},
        {"top1_changes": 2},
        {"score_changes": 6},
        {"step_changes": 0},
        {"int_changes": 257 * 2048},
        {"columns": ev.V + 1},
        {"changed_per_row": [7]},
    ],
)
def test_limits(bad):
    data, proof = example()
    data["variants"]["w1g256"].update(bad)
    sign(data)
    with pytest.raises(ValueError):
        check.validate(data, proof, git=False)


@pytest.mark.parametrize("bad", [{"width": 7}, {"old": "d" * 64}, {"new": "d" * 64}])
def test_cross_width(bad):
    data, proof = example()
    data["variants"]["w1g128"]["scores"][-1].update(bad)
    sign(data)
    with pytest.raises(ValueError):
        check.validate(data, proof, git=False)
