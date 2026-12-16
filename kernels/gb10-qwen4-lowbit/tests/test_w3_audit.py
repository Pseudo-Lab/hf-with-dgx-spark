"""Reject a silent fallback or draft change in the cyclic W3 crossover."""

import pytest

import w3_check as w


def trial(key):
    rust, draft = w.methods(key)
    pair = ["w3_up", "w3_down"] if rust else ["tc_up", "tc_down"]
    return {
        "method": key,
        "calls": pair * (320 if draft else 40),
        "rust_matrices": 80 if rust else 0,
        "draft_bytes": w.expert_check.draft_bytes(w.expert_check.PACK) if draft else 0,
        "packed_layers": 4 if draft else 0,
        "load_s": 1.0,
        "capture_s": 0.7,
        "draft_s": 0.6,
        "prepare_s": 1.1,
    }


@pytest.mark.parametrize("key", tuple("ABCD"))
def test_crossover(key):
    row = trial(key)
    w.setup(row)
    calls = row["calls"]
    for bad in (
        {"calls": calls[:-2]},
        {"calls": calls + calls[:80]},
        {"calls": calls[::-1]},
        {"calls": ["ph_up", "ph_down"] * 80},
        {"calls": trial("A" if row["rust_matrices"] else "B")["calls"]},
        {"rust_matrices": 79},
        {"packed_layers": 1},
        {"draft_bytes": 1},
        {"prepare_s": float("nan")},
    ):
        with pytest.raises(ValueError):
            w.setup({**row, **bad})


def test_w3_only():
    row = {**trial("C"), "profile": w.core.inv.BASE, "method": "W"}
    check = w.responses.projections
    check(row, rust_w3=True)
    with pytest.raises(ValueError):
        check(row)
    for bad in (
        {"calls": []},
        {"calls": trial("D")["calls"]},
        {"draft_s": 0.0},
        {"profile": "parity-h16"},
        {"rust_matrices": 40},
        {"method": "T"},
    ):
        with pytest.raises(ValueError):
            check({**row, **bad}, rust_w3=True)


@pytest.mark.parametrize("key", ["full", "source_matrices", "baseline"])
def test_prior(key):
    before = {"full": [1], "source_matrices": ["xyz"], "baseline": "abc"}
    with pytest.raises(ValueError, match="Changed W3"):
        w.responses.compare_w3(before, {**before, key: None}, [])


def mixed_control():
    rows = [[2, 2]] * 13 + [[2, 3]] + [[3, 3]] * 26
    return {"profile": w.core.FIT3, "options": {"bits": rows}}


@pytest.mark.parametrize("key", tuple("ABCD"))
def test_mixed_calls(key):
    control = mixed_control()
    rust, draft = w.methods(key)
    up, down, up3, down3 = (
        ("w2_up", "w2_down", "w3_up", "w3_down")
        if rust
        else ("tc2_up", "tc2_down", "tc_up", "tc_down")
    )
    expected = ([up, down] * 13 + [up, down3] + [up3, down3] * 26) * (8 if draft else 1)
    row = {**trial(key), "calls": expected}
    w.setup(row, control)
    with pytest.raises(ValueError):
        w.setup(trial(key), control)
    with pytest.raises(ValueError):
        w.setup(row)
    wrong = expected.copy()
    wrong[26], wrong[28] = wrong[28], wrong[26]
    with pytest.raises(ValueError):
        w.setup({**row, "calls": wrong}, control)
    control["options"]["bits"][13] = [3, 2]
    with pytest.raises(ValueError):
        w.setup(row, control)


def test_mixed_score_dispatch():
    control = mixed_control()
    calls = w.core.cyclic_calls(control, True) * 8
    row = {**trial("C"), "profile": w.core.FIT3, "method": "M", "calls": calls}
    w.responses.projections(row, control=control)
    for k, v in (
        ("calls", calls[:-1]),
        ("calls", trial("C")["calls"]),
        ("method", "W"),
        ("rust_matrices", 79),
    ):
        with pytest.raises(ValueError):
            w.responses.projections({**row, k: v}, control=control)
    with pytest.raises(ValueError):
        w.responses.projections(row, control=control, rust_w3=True)
