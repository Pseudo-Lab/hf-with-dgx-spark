"""Detect comparing free continuations as though their input tokens were matched."""

import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fla_replay as runner
import fla_replay_check as check


def sample():
    ref = check.ev.read(check.ev.OUT / "reference.json")["traces"]["short"]
    zero = {
        "bits": [0] * 128,
        "max_abs": [0.0] * 128,
        "tv": [0.0] * 128,
        "kl": [0.0] * 128,
    }
    rec = {
        "history": ref["output"][:],
        "predictions": {k: copy.deepcopy(ref) for k in check.VARIANTS},
        "distances": {k: copy.deepcopy(zero) for k in check.PAIRS},
        "free": [
            {
                "arm": arm,
                "ids": ref["output"][:32],
                "ttft_ms": 100.0,
                "total_ms": 3210.0,
                "decode_tok_s": 10.0,
            }
            for arm in check.SCHEDULE
        ],
    }
    actual = {"trace": copy.deepcopy(ref), "changed_logits": [0] * 128}
    return rec, ref, actual


def test_fork():
    rec, ref, actual = sample()
    for trace in (actual["trace"], rec["predictions"]["fla"]):
        trace["output"][37] = 1 + (ref["output"][37] == 1)
        trace["raw_sha256"] = "0" * 64
    actual["trace"]["output"][38] = 1 + (ref["output"][38] == 1)
    actual["changed_logits"][37:39] = [2, 10]
    for k in ("fla", "late_vs_fla"):
        rec["distances"][k]["bits"][37] = 2
        rec["distances"][k]["max_abs"][37] = 1
    result = check.case(rec, "short", ref, actual)
    assert result["forced"]["fla"]["changed_ids"] == [37]
    assert result["matched_steps_of_free_generation"] == 38
    assert result["free"]["torch"]["decode_tok_s"] == pytest.approx(10.0)
    actual["changed_logits"][37] = 3
    with pytest.raises(ValueError, match="FLA prefix"):
        check.case(rec, "short", ref, actual)


@pytest.mark.parametrize(
    "change", ["id", "history", "order", "tv", "cache", "time", "n", "logits"]
)
def test_reject(change):
    rec, ref, actual = sample()
    match change:
        case "id":
            rec["free"][1]["ids"][0] = 0
        case "history":
            rec["history"][0] = -1
        case "order":
            rec["free"].pop()
        case "tv":
            rec["distances"]["fla"]["tv"][1] = 1.1
        case "cache":
            rec["predictions"]["krew"]["cache"]["keys"]["sha256"] = "9" * 64
        case "time":
            rec["free"][0]["total_ms"] = 3000
        case "n":
            rec["distances"]["late"]["bits"].pop()
        case "logits":
            rec["distances"]["norm_only"]["bits"][0] = 1
    with pytest.raises(ValueError):
        check.case(rec, "short", ref, actual)


def test_preserves_raw():
    scores = torch.tensor([[0.0, 3.0, -1.0]])
    saved = scores.clone()
    history = runner.History(1, torch.tensor([[1, 2]]))
    masked = history(torch.tensor([[2, 1]]), scores)
    assert masked.argmax(1).item() == 2 and torch.equal(scores, saved)
    stats = runner.distance(saved, saved)
    assert all(row == [0] for row in stats.values())
    other = saved.clone()
    other[0, 0] = -0.0
    assert runner.distance(saved, other)["bits"] == [1]
