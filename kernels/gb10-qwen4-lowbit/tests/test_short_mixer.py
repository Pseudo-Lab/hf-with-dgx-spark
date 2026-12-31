"""Short-graph experiment boundaries, reconstruction and timing order."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import short_mixer_check as check


@pytest.mark.parametrize("profile", check.MODELS)
def test_graph_contract(profile):
    p = check.names(profile, True)
    assert len(p) == 9 * 81 * 2
    assert check.names(profile, False) == []
    for name, width in zip(p, [8] * (8 * 162) + [16] * 162, strict=True):
        assert name.endswith(str(width))
        assert ("_i8_" in name) == (profile == "channel4")


@pytest.mark.parametrize("bad", [None, 1, "True"])
def test_bad_graph_switch(bad):
    with pytest.raises(ValueError):
        check.names("lossless-plus", bad)


def valid():
    return {
        "ttft_ms": 100.0,
        "total_ms": 1101.0,
        "decode_tok_s": 127.0,
        "output_sha256": "a" * 64,
    }


@pytest.mark.parametrize(
    "key,value",
    [
        ("ttft_ms", 0.0),
        ("total_ms", 1099.0),
        ("decode_tok_s", 110.0),
        ("total_ms", float("inf")),
        ("output_sha256", "b" * 64),
    ],
)
def test_timing_contract(key, value):
    r = valid()
    check.clock(r, r)
    with pytest.raises(ValueError):
        check.clock({**r, key: value}, r)


def test_pooled_rates():
    r = valid()
    s = {**r, "total_ms": 2101.0, "decode_tok_s": 63.5}
    res = check.rates([r, s])
    assert res["all_tok_s"] == pytest.approx(256 / 3.202)
    assert res["decode_tok_s"] == pytest.approx(254 / 3)
    assert res["first_ms"] == 100.0
    assert res["generations"] == 2


def test_width_verification():
    with pytest.raises(ValueError):
        check.audit_width([], 8, [], [])
    with pytest.raises(ValueError):
        check.audit_width([{}] * 81, 7, [{}] * 81, [{}] * 81)


def test_ordered_calls(monkeypatch):
    proofs = {k: {"output_sha256": "a" * 64} for k in check.CASES}
    monkeypatch.setattr(check, "proof", lambda t, n: 32)
    monkeypatch.setattr(check, "mask", lambda t: t)
    d = {"passes": [], "schedule": "a" * 64, "proof": proofs}
    for m in check.ORDER:
        d["passes"].append(
            {
                "arm": m,
                "calls": check.names("channel4", m == "B"),
                "proof": check.ev.fingerprint(proofs),
                "schedule": d["schedule"],
                "peak": 2**34,
                "settings": {
                    **check.source.settings("channel4", "rust"),
                    "rust_short_mixer": m == "B",
                },
                "timed": [{**valid(), "case": k} for k in [*proofs, *reversed(proofs)]],
            }
        )
    ctrl = {"traces": proofs}
    assert check.answer(d, "channel4", ctrl)["times"]["A"]["generations"] == 24
    for field, value in [
        ("schedule", "0" * 64),
        ("arm", "A"),
        ("proof", "a" * 64),
        ("calls", []),
        ("settings", {}),
        ("timed", []),
    ]:
        bad = [*d["passes"]]
        bad[1] = {**bad[1], field: value}
        with pytest.raises(ValueError):
            check.answer({**d, "passes": bad}, "channel4", ctrl)
