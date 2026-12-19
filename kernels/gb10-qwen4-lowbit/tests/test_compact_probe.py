"""Verify that reduced proposals only affect scheduling, never the target record."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compact_probe_check as check


def record():
    return check.ev.read(check.PANEL / "compact-mtp/probe.json")


def test_sizes_and_rates():
    d = record()
    out = check.verify(d, check.PANEL)
    assert set(out["prompt"]) == set("ABCDE")
    assert out["cache"] == 121167040
    assert (
        sum(len(r) for r in d["proof_events"]["A"].values())
        == out["prompt"]["A"]["all"]["rounds"]
    )
    assert d["layout"]["E"]["rows"] == 72480
    assert d["layout"]["B"]["rows"] == 39840
    assert d["layout"]["A"]["draft_bytes"] - d["layout"]["B"]["draft_bytes"] == 59723520
    assert len(d["measure"]) == 60


@pytest.mark.parametrize(
    "field",
    (
        "dirty",
        "cache",
        "proof",
        "short",
        "map",
        "event",
        "timing",
        "order",
        "count",
        "driver",
        "rep",
        "rows",
    ),
)
def test_invalid_probe(field):
    d = record()
    if field == "dirty":
        d["build"]["gb10-qwen4-lowbit"]["kernel"]["dirty"] = True
    if field == "cache":
        d["proof"]["code"]["cache"]["groups"]["elements"] -= 1
    if field == "proof":
        d["proof_digests"][20] = "0" * 64
    if field == "short":
        d["proof"]["short"]["raw_sha256"] = "0" * 64
    if field == "map":
        d["layout"]["B"]["map_sha256"] = d["layout"]["D"]["map_sha256"]
    if field == "event":
        d["proof_events"]["C"]["code"][0] = [1, 1, 2]
    if field == "timing":
        d["measure"][5]["total_ms"] = 1
    if field == "order":
        d["measure"][11], d["measure"][12] = d["measure"][12], d["measure"][11]
    if field == "count":
        d["measure"].pop()
    if field == "driver":
        d["driver"] = "0" * 64
    if field == "rep":
        d["measure"][15]["rep"] = 1
    if field == "rows":
        d["layout"]["B"]["rows"] = 32768
    d.pop("verified")
    d["verified"] = check.ev.fingerprint(d)
    with pytest.raises(ValueError):
        check.verify(d, check.PANEL)
