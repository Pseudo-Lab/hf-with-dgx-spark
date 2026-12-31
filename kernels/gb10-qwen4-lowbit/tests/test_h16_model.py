"""Invalid refinements must be detectable without access to any model weights."""

import copy

import pytest
import torch

import h16_model_check as h
import study


def fixture():
    before = {"cache": {"sha256": "2" * 64}}
    rows = [
        {
            "layer": i,
            "part": p,
            "panels": m * k * 2,
            "values_changed": 128,
            "weighted_improved": 12,
            "plain_improved": 10,
            "scale": 6,
            "gain": 8,
            "signs": 1,
            "weighted_before": 2.25,
            "weighted_after": 2.0,
            "plain_before": 1.5,
            "plain_after": 1.25,
            "seconds": 0.125,
            "violations": 0,
        }
        for i in range(40)
        for p, (m, k) in h.inv.PARTS.items()
    ]
    return {
        "refit": {"rows": rows, "source": "2" * 64, "verified": h.ev.fingerprint(rows)}
    }, before


def test_unchanged_width():
    old, budget = h.plans.layout(h.BEFORE, h.ev.OUT)
    new, after = h.plans.layout(h.AFTER, h.ev.OUT)
    assert budget == after and new == dict(old, polish=True)
    assert study._from_h16(h.AFTER, True) is study.polish_h16
    assert study._from_h16("ring-mid", True) is study.strip_h16
    for args in [(h.AFTER, False), (h.BEFORE, True), ("ring-mid", False), ("w3", True)]:
        with pytest.raises(ValueError):
            study._from_h16(*args)


def test_audit():
    d, before = fixture()
    totals = h.refit(d, before)["all"]
    assert totals["panels"] == 251658240
    assert totals["weighted_improved"] == 12 * 80
    assert totals["plain_delta_pct"] == pytest.approx(-100 / 6)
    d["refit"]["rows"][0]["seconds"] = 0.25
    with pytest.raises(ValueError):
        h.refit(d, before)


@pytest.mark.parametrize(
    "change",
    [
        {"part": "down"},
        {"layer": 23},
        {"panels": 5},
        {"violations": 1},
        {"signs": 13},
        {"values_changed": 3},
        {"plain_improved": 13},
        {"scale": 0, "gain": 0},
        {"weighted_after": 2.25},
        {"plain_after": 1.75},
        {"weighted_after": float("inf")},
        {"seconds": 0},
        {"values_changed": True},
    ],
)
def test_mutations(change):
    d, before = fixture()
    rows = d["refit"]["rows"]
    rows[0].update(change)
    with pytest.raises(ValueError):
        d["refit"]["verified"] = h.ev.fingerprint(rows)
        h.refit(d, before)


def test_actual_bf16():
    origin = torch.zeros((1, 3, 128), dtype=torch.bfloat16)
    p = torch.ones(1, 128)
    p[0, 1] = 2
    y, z = origin.clone(), origin.clone()
    y[0, 0, 0] = 1
    a, b, c, d, panels, values, improved, bad = study._panel_scores(origin, p, y, z)
    assert [a, b, c, d, panels, values, improved, bad] == [1, 1, 0, 0, 1, 1, 1, 0]
    z[0, 0, 1] = 0.75
    assert int(study._panel_scores(origin, p, y, z)[-1]) == 1
    assert int(study._panel_scores(origin, p, z, y)[-1]) == 1
    y[0, 1, 8] = -0.0
    assert int(study._panel_scores(origin, p, y, z)[-1]) == 2


def test_retained_groups():
    cost = h.budgets.parity_storage(3, 0, 0)
    n = h.budgets.EXPERTS // 128
    groups = {
        "routed": [
            320,
            cost["expert_codes_bytes"] + cost["expert_metadata_bytes"] - 2 * n,
            "2" * 64,
        ],
        "ple": [1, cost["ple_bytes"], "3" * 64],
        "other": [8, cost["packed_linear_bytes"] + cost["other_bytes"] + 280, "4" * 64],
    }
    nbytes = sum(v[1] for v in groups.values()) + 14 * n
    records = {}
    data = {}
    for index, k in enumerate((h.BEFORE, h.AFTER)):
        meta = {"sha256": str(index) * 64, "bytes": nbytes + 16}
        records[k] = {"cache": meta, "model_bytes": nbytes}
        data[k] = dict(
            **meta,
            header=16,
            groups=copy.deepcopy(groups),
            scales=str(index + 2) * 64,
            codes=str(index + 3) * 64,
        )

    def sign():
        data["verified"] = h.ev.fingerprint({k: data[k] for k in records})

    sign()
    h.validate(data, records)
    data[h.AFTER]["groups"]["routed"][-1] = "c" * 64
    sign()
    with pytest.raises(ValueError):
        h.validate(data, records)
