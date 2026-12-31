"""A closed path may only replace symbols. Check scale bits, signs and budgets."""

from copy import deepcopy

import pytest
import torch

import plans
import quant_compare as qc
import signed_weights as scan
import signed_weights_check as audit

MODE = audit.modes("ring-fit3")


def test_ring_profile():
    name = "ring-fit3"
    base = plans.RING[name]
    assert base == "cyclic-fit3" and (base, name) in qc.CONTRASTS
    assert MODE == {"cyclic": True, "closed": True}
    if not (qc.ev.OUT / "moment-costs.json").is_file():
        pytest.skip("Requires the model's analytical allocation")
    before, old_budget = plans.layout(base, qc.ev.OUT)
    after, new_budget = plans.layout(name, qc.ev.OUT)
    assert after == dict(before, closed_search=True) and old_budget == new_budget
    assert before["signed_scales"] and before["cyclic"] and before["group"] == 128
    assert max(new_budget["model_bpw"], new_budget["expert_bpw"]) < 3
    specs = list(audit.specs(after, cyclic=True))
    assert len(specs) == 80 and sum(r[-2] for r in specs) == 32_212_254_720
    assert all(r[-3] in (2, 3) and r[-1] == 128 for r in specs)
    old = {
        "profile": base,
        "options": before,
        "quality": {"kmmlu": [], "checks": []},
        "storage": old_budget,
        "model_bytes": old_budget["model_bytes"] + 280,
    }
    new = dict(old, profile=name, options=after)
    for changed in (
        {"options": dict(after, closed_search=False)},
        {"options": dict(after, cyclic=False)},
        {"options": dict(after, group=64)},
        {"model_bytes": 1},
        {"storage": {}},
    ):
        with pytest.raises(ValueError, match="closed-search control"):
            qc.compare(old, new | changed, [], [])


@pytest.mark.parametrize("bits", (2, 3))
def test_only_codes_may_change(kernel, bits):
    tc = kernel.trellis
    a = torch.nn.Module()
    a.expert = tc.Expert((1, 16, 128), bits, 128, "cpu", cyclic=True)
    a.table = tc.Table(6, 2, "cpu")
    for u in a.buffers():
        u.zero_()
    b = deepcopy(a)
    b.expert.low.fill_(12)
    if bits == 3:
        b.expert.high.fill_(1)
    fixed = sum(u.nbytes for u in a.buffers()) - 16 * 128 * bits // 8
    assert scan.fixed(kernel, a, b, **MODE) == fixed
    with pytest.raises(ValueError, match="path mode"):
        scan.fixed(kernel, a, b, cyclic=True)
    for t in (b.expert.scale, b.expert.column, b.table.scale, b.table.weight):
        t.view(torch.uint8).flatten()[-1] = 128
        with pytest.raises(ValueError, match="Changed fixed tensor"):
            scan.fixed(kernel, a, b, **MODE)
        t.zero_()


def test_no_regression_even_when_the_sum_improves():
    x = torch.zeros(4, 128).bfloat16()
    initial = x.clone()
    initial[0] = 2
    y = x.clone()
    y[-1] = 1
    scale = torch.tensor([0, -1, -1, 1], dtype=torch.float16)
    spec = (0, "down", 3, 512, 128)

    def scan_one(s):
        return scan.score([(x, initial, y, 1.0)], 0, "down", 3, 128, scale, s, **MODE)

    row = scan_one(scale)
    assert row["original"] > row["refined"] and row["worse"] == 1
    with pytest.raises(ValueError, match="panel error"):
        audit.validate_row(row, spec, **MODE)
    y.zero_()
    good = scan_one(scale)
    assert good["improved"] == 1 and good["negative"] == 2
    audit.validate_row(good, spec, **MODE)
    changed = scale.clone()
    changed[0] = -0.0
    assert torch.equal(scale, changed)
    with pytest.raises(ValueError, match="FP16 scale"):
        scan_one(changed)
    with pytest.raises(ValueError, match="cyclic path"):
        audit.metric(False, True)


def test_repeated_cyclic_measurement():
    key = "cyclic-fit3"
    row = {
        "index": 2,
        "part": "down",
        "bits": 3,
        "values": 512,
        "group": 128,
        "energy": 3.0,
        "negative": 2,
    }
    first = {
        "candidate": key,
        "cache": {key: "same"},
        "rows": [dict(row, cyclic=1)],
        "fixed_bytes": 42,
    }
    current = {
        "prior": key,
        "cache": {key: "same"},
        "rows": [dict(row, original=1)],
        "fixed_bytes": 50,
    }
    audit.shared_control(current, first)
    for patch in (
        {"cache": {key: "changed"}},
        {"rows": [dict(row, original=2)]},
        {"rows": [dict(row, original=1, negative=1)]},
        {"rows": []},
        {"fixed_bytes": 42},
    ):
        with pytest.raises(ValueError):
            audit.shared_control(current | patch, first)
