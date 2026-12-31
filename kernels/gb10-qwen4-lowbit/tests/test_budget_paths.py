"""Recheck exact boundaries including the shared 512-byte tables and paired answers."""

import argparse
from fractions import Fraction

import pytest

import budget_paths as b


def test_table_changes_exact_limit():
    rows = b.collect()
    assert len(rows) == len({r["profile"] for r in rows}) == 13
    model, text, expert = [
        {r["profile"] for r in b.select(rows, scope, Fraction(4))} for scope in b.COUNTS
    ]
    assert text - model == {"microscale"}
    assert model == expert == set(b.PROFILE_NAMES) - {"microscale", "reference"}
    assert [r["profile"] for r in b.select(rows, "model", 3)] == ["channel-3"]
    p4 = next(r for r in rows if r["profile"] == "microscale")
    assert p4["expert_bytes"] == b.COUNTS["expert"] // 2 + 512
    assert f"{p4['expert_bpw']:.6f}" == "4.000000"
    exact = Fraction(8 * p4["expert_bytes"], b.COUNTS["expert"])
    assert b.select([p4], "expert", exact) == [p4]
    assert b.select([p4], "expert", exact - Fraction(1, b.COUNTS["expert"])) == []
    for row in rows:
        assert row["correct"] == 306 + row["wrong_to_correct"] - row["correct_to_wrong"]


def test_refuse_inconsistent_bytes_and_input_ids():
    k = "expert4"
    d = b.ev.read(b.PANEL / (b.sources(k)[0] + ".json"))
    with pytest.raises(ValueError, match="tables"):
        b.storage(k, {**d, "tables": 0})
    with pytest.raises(ValueError, match="tables"):
        b.storage(k, {**d, "target_bytes": d["target_bytes"] - 1})
    with pytest.raises(ValueError, match="tables"):
        b.storage(k, {**d, "matrices": d["matrices"][:-1]})
    ref = b.ev.read(b.PANEL / "holdout/reference.json")
    d["results"][0], d["results"][1] = d["results"][1], d["results"][0]
    with pytest.raises(ValueError, match="questions"):
        b.outcomes(ref, d)


@pytest.mark.parametrize("scope,limit", [("text", -1), ("model", 0), ("size", 4)])
def test_refuse_bad_filter(scope, limit):
    with pytest.raises(ValueError):
        b.select([], scope, limit)


@pytest.mark.parametrize("value", ["0", "-1", "1/0", "nan", "inf"])
def test_invalid_command_limits(value):
    with pytest.raises(argparse.ArgumentTypeError):
        b.limit_arg(value)
    assert b.limit_arg("3.5") == Fraction(7, 2)
