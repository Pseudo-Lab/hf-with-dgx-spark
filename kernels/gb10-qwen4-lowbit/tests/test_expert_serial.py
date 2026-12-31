"""Reject crossed references or release a changed queue before reading timings."""

import pytest

import expert_serial_check as check


def test_order():
    assert check.ORDER == (
        "channel4",
        "expert4",
        "expert35",
        "expert35",
        "expert4",
        "channel4",
    )
    with pytest.raises(ValueError, match="Unknown target"):
        check.references(None, "some-other-profile", False)


@pytest.mark.parametrize(
    "key,new_value",
    [
        ("slot", False),
        ("collected", False),
        ("profile", "expert35"),
        ("checked", "wrong"),
        ("cache", "wrong"),
        ("depth", 8),
        ("capacity", 4096),
        ("prefix", 32768),
        ("load_ns", 0),
        ("answers", "changed"),
        ("config", "expert4"),
    ],
)
def test_metadata(monkeypatch, key, new_value):
    monkeypatch.setattr(check.retrieval_check, "provenance", lambda *args, **kw: None)
    monkeypatch.setattr(check.mtp, "account", lambda *args, **kw: None)
    monkeypatch.setattr(check.mtp.rust, "detail", lambda *args, **kw: "passed")
    ref = ({}, {}, {"verified": "proof", "results": []}, "source")
    d = {
        "slot": 0,
        "collected": True,
        "profile": "channel4",
        "config": "channel4",
        "capacity": 2048,
        "depth": 7,
        "prefix": 65536,
        "build": {"low": {"kernel": {"commit": "sample"}}},
        "checked": "source",
        "cache": "source",
        "load_ns": 10,
        "answers": "proof",
        "inputs": check.holdout.INPUT_SHA,
        "bits": check.mtp.expert_check.PACK,
        "control": check.ev.fingerprint({}),
        "run": {"timed": []},
        "proof": [],
    }
    assert check.verify(d, 0, ref, False) == "passed"
    d[key] = new_value
    with pytest.raises(ValueError, match="Changed single"):
        check.verify(d, 0, ref, False)
