"""The independent public measurement must preserve stock inputs and outputs."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stock_repeat as repeat


def record():
    source = repeat.ev.read(repeat.matchup.ROOT / "public-reference.json")
    control = repeat.ev.read(repeat.ev.OUT / "reference.json")
    actual = deepcopy(source)
    actual["public"]["samples"][0]["total_ms"] += 1.0
    return source, actual, control


def run(src, actual, control):
    actual.pop("verified")
    actual["verified"] = repeat.ev.fingerprint(actual)
    return repeat.reconcile(src, actual, control, False)


def test_paired_repeat():
    a, b, c = record()
    result = run(a, b, c)
    assert result["public"]["same_ids"] == 24
    ratio = result["isolated_over_first"]
    assert ratio["decode_tok_s"]["ties"] == 12
    assert ratio["e2e_tok_s"]["ties"] == 11
    with pytest.raises(ValueError, match="separate measurement"):
        repeat.reconcile(a, a, c, False)


@pytest.mark.parametrize(
    "change", ["input_sha256", "ids_sha256", "output_sha256", "quick", "driver"]
)
def test_reject_changed_repeat(change):
    a, b, c = record()
    if change == "quick":
        next(iter(b["quick"]["cases"].values()))[1]["output_sha256"] = "f" * 64
    elif change == "driver":
        b["sources"]["public_original.py"] = "e" * 64
    else:
        b["public"]["samples"][7][change] = "d" * 64
    with pytest.raises(ValueError):
        run(a, b, c)
