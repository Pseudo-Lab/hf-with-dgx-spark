"""Keep the fixed MTP7 proposal screen separate from the answer panel."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import threshold_answers_check as verify


def sample():
    prior = {
        "verified": "probe",
        "proof": {"fixed": "hash"},
        "events": {
            "A": {"fixed": {"blocks": [[2, 2, 1]]}},
            "C": {"fixed": {"blocks": [[4, 4, 3]]}},
        },
    }
    refs = None, {"ctrl": 1}, {"verified": "target"}, "cache"
    data = {
        "build": {"package": {"kernel": {"commit": "abc"}}},
        "capacity": 2048,
        "depth": 7,
        "bits": verify.common.expert_check.PACK,
        "control": verify.ev.fingerprint(refs[1]),
        "profile": "channel4",
        "cache": "cache",
        "inputs": verify.holdout.INPUT_SHA,
        "pilot": prior["verified"],
        "answers": "target",
        "full": {"A": [], "C": []},
        "runs": [],
    }
    for key in "ACCA":
        prep = {
            "condition": key,
            "thresholds": None if key == "A" else [0.33, 0.6],
            "wide_suffix": True,
            "rust_shortlist": False,
            "proof": verify.ev.fingerprint(prior["proof"]),
            "schedule": verify.ev.fingerprint(
                {"fixed": prior["events"][key]["fixed"]["blocks"]}
            ),
        }
        data["runs"].append({"preflight": prep})
    return data, refs, prior


def test_matched_order(monkeypatch):
    call = Mock()
    monkeypatch.setattr(verify.common, "account", call)
    d, refs, prior = sample()
    verify.gates(d, refs, prior)
    assert call.call_count == 4
    assert all(c.args[1:3] == ("channel4", "rust") for c in call.call_args_list)
    d["runs"][2], d["runs"][3] = d["runs"][3], d["runs"][2]
    with pytest.raises(ValueError):
        verify.gates(d, refs, prior)
    with pytest.raises(ValueError):
        verify.limits("D")


@pytest.mark.parametrize(
    "key,value",
    [
        ("profile", "ring-mid"),
        ("pilot", "other"),
        ("cache", None),
        ("inputs", "abc"),
        ("answers", False),
        ("depth", 5),
        ("full", {"A": []}),
    ],
)
def test_reject_mixed_targets(key, value, monkeypatch):
    monkeypatch.setattr(verify.common, "account", Mock())
    d, refs, prior = sample()
    d[key] = value
    with pytest.raises(ValueError):
        verify.gates(d, refs, prior)


@pytest.mark.parametrize(
    "field,value",
    [
        ("condition", "A"),
        ("thresholds", None),
        ("thresholds", [0.33, 0.59999]),
        ("proof", "hash"),
        ("wide_suffix", False),
        ("rust_shortlist", True),
        ("schedule", "other"),
    ],
)
def test_reject_different_proposals(field, value):
    d, _, prior = sample()
    row = d["runs"][1]["preflight"]
    row[field] = value
    with pytest.raises(ValueError):
        verify.preflight(row, "C", prior)


def test_selected_unchanged(monkeypatch):
    _d, refs, prior = sample()
    summary = {"selected": "C"}
    monkeypatch.setattr(
        verify.ev, "read", lambda p: summary if p.name == "summary.json" else prior
    )
    monkeypatch.setattr(verify.probe, "audit", lambda *args: summary)
    args = SimpleNamespace(folder=Path("unused"), panel=Path("panel"), git=True)
    assert verify.pilot(args, refs) is prior
    summary["selected"] = "D"
    with pytest.raises(ValueError):
        verify.pilot(args, refs)
