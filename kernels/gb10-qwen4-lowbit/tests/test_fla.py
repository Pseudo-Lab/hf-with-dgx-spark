"""Reject missing gates, truncated replays and unpinned local files on a CPU."""

import base64
import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fla_check as check
import fla_package as fp


def case():
    base = check.ev.read(check.ev.OUT / "reference.json")["traces"]["short"]
    trace = copy.deepcopy(base)
    trace["output"][2] = 1 + (trace["output"][2] == 1)
    trace["raw_sha256"] = "7" * 64
    return base, {
        "prompt": 49,
        "calls": 3840,
        "mapped": 3840,
        "trace": trace,
        "changed_logits": [5, 4, 2, 9] + [0] * 124,
        "totals": dict.fromkeys(check.FIELDS, 0)
        | {"max_abs": 0.5, "fla": 1, "late": 1},
        "changed_by_layer": [1] + [0] * 29,
        "changed_by_step": [1] + [0] * 127,
        "timings": [[[arm, 60] for arm in check.ORDER] for _ in range(2)],
    }


def test_stop_at_first_different_id():
    base, rec = case()
    result = check.compare(rec, "short", base)
    assert result["same_input_steps"] == 3
    assert result["changed_logits_same_input"] == 11
    assert result["prefill_us"] == dict.fromkeys(check.ARMS, 2)


@pytest.mark.parametrize(
    "key,value",
    [
        ("calls", 3839),
        ("mapped", 0),
        ("changed_by_step", [0] * 128),
        ("changed_logits", [0] * 128),
        ("changed_by_layer", [1]),
    ],
)
def test_wrong_trace(key, value):
    base, rec = case()
    rec[key] = value
    with pytest.raises(ValueError):
        check.compare(rec, "short", base)


@pytest.mark.parametrize(
    "key,value",
    [
        ("max_abs", float("nan")),
        ("krew", 1),
        ("fla", 2),
        ("staged", 1),
        ("nonfinite", 1),
        ("late_vs_fla", 3),
    ],
)
def test_wrong_totals(key, value):
    base, rec = case()
    rec["totals"][key] = value
    with pytest.raises(ValueError):
        check.compare(rec, "short", base)


def test_missing_replay():
    base, rec = case()
    rec["timings"][0].pop()
    with pytest.raises(ValueError, match="measurement"):
        check.compare(rec, "short", base)


def test_verified_local(monkeypatch, tmp_path):
    p = tmp_path / "test/build/torch-cuda"
    p.mkdir(parents=True)
    (p / "mod.py").write_bytes(b"pass")
    digest = base64.b64encode(hashlib.sha256(b"pass").digest()).decode()
    data = json.dumps(
        {
            "name": "test",
            "version": 3,
            "digest": {"algorithm": "sha256", "files": {"mod.py": digest}},
        }
    ).encode()
    (p / "metadata.json").write_bytes(data)
    (p / "metadata.json.sigstore").touch()
    monkeypatch.setattr(
        fp,
        "PINS",
        {
            "test": {
                "metadata": hashlib.sha256(data).hexdigest(),
                "major": 3,
                "files": 1,
            }
        },
    )
    fp.verify(tmp_path)
    (p / "unexpected.py").touch()
    with pytest.raises(ValueError, match="clean snapshot"):
        fp.verify(tmp_path)
    (p / "unexpected.py").unlink()
    (p / "mod.py").write_bytes(b"altered")
    with pytest.raises(ValueError, match="Changed pinned"):
        fp.verify(tmp_path)
