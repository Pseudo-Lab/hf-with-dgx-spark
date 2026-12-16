import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import budgets
import plans
import quant_compare as qc


@pytest.mark.parametrize("bits,ple", ((2, 2), (3, 2), (3, 3)))
def test_trellis_budget(bits, ple):
    plan = [[bits, 4], [4, bits]] * 20
    old = budgets.storage(plan, 64, True, ple, "hybrid")
    new = budgets.storage(plan, 64, True, ple, "hybrid", trellis=True)
    change = (32 << ple) - (4 << ple)
    assert new["ple_bytes"] == old["ple_bytes"] + change
    saved = 20 * ((1024 + 2048) * 256 * 4 - 2 * (64 << (2 * bits)))
    assert new["expert_metadata_bytes"] == old["expert_metadata_bytes"] - saved
    assert new["model_bytes"] == old["model_bytes"] - saved + change
    assert new["expert_codes_bytes"] == old["expert_codes_bytes"]
    with pytest.raises(ValueError):
        budgets.storage(plan, 64, False, ple, "hybrid", trellis=True)


@pytest.mark.parametrize("profile", tuple(plans.TRELLIS))
def test_trellis_control(profile):
    prior = plans.TRELLIS[profile]
    record = qc.ev.OUT / "moment-costs.json"
    if not record.is_file():
        pytest.skip("Requires the model's allocation record")
    o, old = plans.layout(prior, record.parent)
    v, new = plans.layout(profile, record.parent)
    assert dict(o, trellis=True) == v
    assert new["model_bytes"] < old["model_bytes"]
    assert max(new["model_bpw"], new["expert_bpw"]) <= plans.CHANNEL[prior][1]
    a = {"quality": {"kmmlu": [], "checks": []}, "profile": prior, "options": o}
    b = dict(a)
    b.update(profile=profile, options=dict(v, group=128))
    with pytest.raises(ValueError, match="trellis control"):
        qc.compare(a, b, [], [])


def test_frozen_plan_inventory():
    fixture = Path(plans.__file__).parent / "fixtures" / "trellis.json"
    data = qc.ev.read(fixture)
    assert (
        qc.ev.fingerprint(data)
        == "0fe2938de9bb1157b004b3fa49b637b96f0b8827ffd19c48145e60ecba733aa2"
    )
    assert set(data["choices"]) == set(plans.TRELLIS) | set(plans.WIDE)
    assert data["checkpoint"] == qc.ev.REVISION
    for key, rec in data["choices"].items():
        plan = [list(map(int, pair)) for pair in rec["expert_pairs"]]
        assert len(plan) == 40
        stat = budgets.storage(
            plan, rec["group"], True, rec["table_bits"], rec["dense"], trellis=True
        )
        assert stat["model_bytes"] == rec["bytes_without_buffers"]
        assert rec["paired_widths"] == plans.TRELLIS.get(key)
        if key == "trellis-fit3":
            assert max(stat["expert_bpw"], stat["model_bpw"]) <= 3
            assert sum(2 * (a - 2) + (b - 2) for a, b in plan) == 79
        if (qc.ev.OUT / "moment-costs.json").is_file():
            opt, measured = plans.layout(key, qc.ev.OUT)
            assert (
                opt["group"] == rec["group"]
                and opt["bits"] == plan
                and measured == stat
            )
    with pytest.raises(ValueError):
        budgets.joint([None] * 40, 2, "extended", 3, trellis128=True)


def test_universal_books(kernel):
    fixture = Path(plans.__file__).parent / "fixtures" / "trellis.json"
    assert (
        qc.ev.fingerprint(kernel.trellis.BOOKS)
        == qc.ev.read(fixture)["centroids_sha256"]
    )


def test_reserved_development_prefix():
    import math

    import quant_compare as qc

    def blocks(early, late):
        data = []
        for i in range(146):
            n = 2047 if i < 145 else 232
            score = early if i < 32 else late
            data.append({"block": i, "nll_sum": math.log(score) * n, "targets": n})
        return data

    a, b = blocks(4, 3), blocks(2, 6)
    runs = qc.subsets(a, b)
    assert runs["development"]["targets"] == 65504
    tail = runs["remaining"]
    assert tail["blocks"] == 114 and tail["targets"] == 231543
    assert runs["development"]["ppl_relative_change"] == pytest.approx(-0.5)
    assert tail["candidate_ppl"] == pytest.approx(6)
    assert tail["block_resample_quantiles"] == pytest.approx([1, 1, 1])
    with pytest.raises(ValueError):
        qc.subsets(a[:32], b[:32])
    b[32]["block"] = 0
    with pytest.raises(ValueError, match="alignment"):
        qc.subsets(a, b)


@pytest.mark.parametrize("profile", tuple(plans.SIGNED))
def test_signed_budget(profile):
    base = plans.SIGNED[profile]
    assert (base, profile) in qc.CONTRASTS
    source = qc.ev.OUT / "moment-costs.json"
    if not source.is_file():
        pytest.skip("Needs the recorded analytical allocation")
    original, budget = plans.layout(base, source.parent)
    expected, cost = plans.layout(profile, source.parent)
    assert cost == budget and expected == dict(original, signed_scales=True)
    options = {
        "quality": {"kmmlu": [], "checks": []},
        "profile": base,
        "options": original,
        "storage": budget,
        "model_bytes": budget["model_bytes"] + 280,
    }
    changed = dict(options, profile=profile, options=dict(expected, group=32))
    with pytest.raises(ValueError, match="signed-scale control"):
        qc.compare(options, changed, [], [])
    with pytest.raises(ValueError, match="signed-scale control"):
        qc.compare(options, dict(changed, options=expected, model_bytes=0), [], [])
