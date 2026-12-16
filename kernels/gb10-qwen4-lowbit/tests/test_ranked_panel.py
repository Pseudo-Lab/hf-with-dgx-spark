"""Check that the joined attention experiment rejects changed records."""

import copy

import pytest

import ranked_panel_check as p


def test_joint_and_split_graphs():
    p.placement({"joint": [30, 450], "split": [900, 0]})
    for a, b in (
        ([29, 450], [900, 0]),
        ([30, 0], [900, 0]),
        ([30, 450], [900, 1]),
        ([30, 450], [450, 0]),
    ):
        with pytest.raises(ValueError):
            p.placement({"joint": a, "split": b})


def test_real_input_control():
    base = {
        "layers": [
            {
                "layer": i,
                "prefix": "1" * 64,
                "projections": "2" * 64,
                **{s: ["3" * 64, "4" * 64] for s in (*p.ARMS, "serial")},
            }
            for i in range(3, 40, 4)
        ],
        "times_us": {k: [123.4] * 12 for k in p.ARMS},
    }
    p.probe(base)
    for field in ("split", "joint", "serial"):
        for slot in (0, 1):
            changed = copy.deepcopy(base)
            changed["layers"][3][field][slot] = "9" * 64
            with pytest.raises(ValueError):
                p.probe(changed)
    for value in (float("nan"), 0, -1, True):
        changed = copy.deepcopy(base)
        changed["times_us"]["split"][0] = value
        with pytest.raises(ValueError):
            p.probe(changed)
    for name in ("prefix", "projections", "layer"):
        changed = copy.deepcopy(base)
        changed["layers"][4][name] = 0
        with pytest.raises(ValueError):
            p.probe(changed)


def test_use_adjacent_pairs():
    assert p.PLAN == (
        "split",
        "joint",
        "joint",
        "split",
        "joint",
        "split",
        "split",
        "joint",
    )
    v = p.paired({"split": [10, 12, 14, 16], "joint": [5, 4, 14, 32]})
    assert v["wins"] == 2 and v["pairs"] == 4 and v["median_ratio"] == 1.5
    assert v["min_ratio"] == 0.5 and v["max_ratio"] == 3
    assert v["split_us"] == 13 and v["joint_us"] == 9.5
    with pytest.raises(ValueError):
        p.paired({"joint": [1, 2], "split": [1]})


def test_verify_every_proposal(monkeypatch):
    monkeypatch.setattr(p.ranked, "check_runs", lambda *args: None)
    samples = {
        "table": {
            "events": [[15, 15, 12, 11]],
            "series_blocks": 1,
            "wide_projected": 16,
        }
    }
    runs = [
        {"method": "mixer", "arm": arm, "samples": copy.deepcopy(samples)}
        for arm in p.PLAN
    ]
    p.trials(runs, {}, samples)
    for field in samples["table"]:
        bad = copy.deepcopy(runs)
        bad[-1]["samples"]["table"][field] = 0
        with pytest.raises(ValueError):
            p.trials(bad, {}, samples)
    with pytest.raises(ValueError):
        p.trials(runs[1:], {}, samples)
