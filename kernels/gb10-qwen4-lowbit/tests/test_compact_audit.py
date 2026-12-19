"""Offline accounting and negative tests for paired MTP runs."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compact_mtp_check as check


@pytest.mark.parametrize("prefix", [None, *check.ROWS])
def test_account_draft_size(prefix):
    layout = check.layout(prefix)
    assert layout["rows"] % 32 == 0
    assert layout["map_bytes"] == (8 * layout["rows"] if prefix else 0)
    assert layout["projection_bytes"] == 288 * layout["rows"]
    assert (
        layout["draft_bytes"]
        == 510076416 + layout["map_bytes"] + layout["projection_bytes"]
    )
    if prefix:
        assert prefix < layout["rows"] < check.ev.V
        check.ev.sha(layout["map_sha256"])


@pytest.mark.parametrize("profile", check.PROFILES)
def test_only_search_changes(profile):
    assert check.settings(profile, "rust") == check.settings(profile, "subset")
    for arm in check.arms(profile):
        config = check.settings(profile, arm)
        assert config["screen_head"] == (profile == "lossless-plus")
        assert config["rust_delta"] == (arm != "base")


@pytest.mark.parametrize(
    "field,wrong",
    [
        ("peak", 0),
        ("arm", "base"),
        ("packed_layers", 2),
        ("rust_ple", 1),
        ("prefill_bytes", 0),
        ("setup_ns", True),
        ("traces", "abc"),
        ("signed_bytes", 0),
        ("delta_bytes", 0),
        ("settings", {}),
        ("layout", check.layout(None)),
    ],
)
def test_wrong_path(field, wrong):
    ctrl = {"traces": {"short": 1, "code": 2}}
    item = {
        "arm": "subset",
        "layout": check.layout(check.PREFIX),
        "settings": check.settings("channel4", "subset"),
        "packed_layers": 4,
        "rust_ple": True,
        "traces": check.ev.fingerprint(ctrl["traces"]),
        "prefill_bytes": check.greedy_check.RESIDENT,
        "peak": 2**36,
        "setup_ns": 1,
        "signed_bytes": 10000,
        "delta_bytes": 7864320,
        "gate_kv_bytes": 0,
    }
    check.account(item, "channel4", "subset", ctrl)
    big = {**item, "layout": check.layout(check.LARGE)}
    check.account(big, "channel4", "subset", ctrl, prefix=check.LARGE)
    with pytest.raises(ValueError):
        check.account(big, "channel4", "subset", ctrl)
    with pytest.raises(ValueError):
        check.account(item, "channel4", "subset", ctrl, prefix=check.LARGE)
    with pytest.raises(ValueError):
        check.account({**item, field: wrong}, "channel4", "subset", ctrl)


@pytest.mark.parametrize("prefix", (8192, 16384, None, 65536.0, False))
def test_wrong_prefix(prefix):
    with pytest.raises(ValueError):
        check.arms("channel4", prefix=prefix)


@pytest.mark.parametrize("profile", ("lossless-plus", "ring-mid"))
def test_large_profile(profile):
    with pytest.raises(ValueError):
        check.arms(profile, prefix=check.LARGE)


@pytest.mark.parametrize(
    ("profile", "prefix"),
    [*((p, check.PREFIX) for p in check.PROFILES), ("channel4", check.LARGE)],
)
def test_paired_order(profile, prefix):
    seq = check.arms(profile, prefix=prefix)
    if prefix == check.LARGE:
        assert seq == ("rust", "subset")
    d = {
        "profile": profile,
        "build": {"one": {"kernel": {"commit": "1"}}},
        "inputs": check.holdout.INPUT_SHA,
        "control": check.ev.fingerprint({}),
        "cache": "c",
        "answers": "d",
        "depth": 7,
        "bits": [8, 4],
        "capacity": 2048,
        "prefix": prefix,
        "full": dict.fromkeys(seq),
        "runs": [{"arm": s} for s in (*seq, *reversed(seq))],
    }
    refs = (None, {}, {"verified": "d"}, "c")
    check.gates(d, profile, refs, prefix=prefix)
    with pytest.raises(ValueError):
        check.gates(
            {**d, "prefix": check.LARGE if prefix == check.PREFIX else check.PREFIX},
            profile,
            refs,
            prefix=prefix,
        )
    d["runs"][-1] = d["runs"][-2]
    with pytest.raises(ValueError):
        check.gates(d, profile, refs, prefix=prefix)
