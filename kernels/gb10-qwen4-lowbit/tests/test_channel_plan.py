"""Separate the difficult-channel objective from the original expert proxy."""

import math

import pytest
import torch

import blend_plan as plan


def test_axis_ties_zero_and_rescaling():
    x = torch.tensor(
        [[[1, 0], [1, 0], [1, 0], [0, 0], [0, 0], [1, 0]]], dtype=torch.bfloat16
    )
    y = torch.tensor(
        [[[7, 0], [-8, 0], [0, 1], [0, 0], [3, 0], [0, 0]]], dtype=torch.bfloat16
    )
    d, zx, zy = plan.direction_loss(x, y)
    s = plan.COSINE_SCALE
    assert d.tolist() == [[0, 2 * s, s, 0, s, s]]
    assert (int(zx.sum()), int(zy.sum())) == (2, 2)
    with pytest.raises(ValueError, match="paired"):
        plan.direction_loss(x, y[:, 1:])


@pytest.mark.parametrize("k", [512, 2048])
def test_keep_each_experts_own_worst_rows(k):
    gen = torch.Generator().manual_seed(421)
    x = torch.randn((9, 256, k), generator=gen).bfloat16()
    y = x.clone()
    # Three equally bad rows in expert 0, one in the last expert.
    y[0, :3].neg_()
    y[-1, 1].zero_()
    info = plan.row_score(x, y)
    scale = plan.COSINE_SCALE
    assert info["total"] == 7 * scale and info["tail"] == 5 * scale
    assert info["loss"] == 5 * scale * k
    assert info["below98"] == info["below99"] == info["below995"] == 4
    assert info["zero_target"] == 1 and info["zero_source"] == 0
    assert info["worst"] == 2 * scale


def test_direction_reference():
    g = torch.Generator().manual_seed(1999)
    x = torch.randn(4, 11, 128, generator=g).bfloat16()
    y = torch.randn(4, 11, 128, generator=g).bfloat16()
    d, _, _ = plan.direction_loss(x, y)
    for a, b, actual in zip(
        x.flatten(0, 1).tolist(),
        y.flatten(0, 1).tolist(),
        d.flatten().tolist(),
        strict=True,
    ):
        norm = math.sqrt(sum(t * t for t in a) * sum(t * t for t in b))
        expected = round(
            (1 - math.fsum(t * u for t, u in zip(a, b, strict=True)) / norm)
            * plan.COSINE_SCALE
        )
        assert expected == actual


def uniform(side, value):
    count = 256 * (1024, 2048)[side]
    return {
        "rows": count,
        "zero_source": 0,
        "zero_target": 0,
        "total": count * value,
        "tail": count // 128 * value,
        "loss": count // 128 * value * (2048, 512)[side],
        "worst": value,
        "below98": 0,
        "below99": 0,
        "below995": 0,
    }


def test_capacity_and_tail_summary():
    rows = [
        {"channels": [[uniform(s, 300 + i), uniform(s, 100)] for s in range(2)]}
        for i in range(40)
    ]
    result = plan.channel_plans(rows)["channel4"]
    mask = result["mask"]
    assert 0 in mask and 3 in mask and mask[-1] == 3
    assert result["resident_bytes"] <= plan.LIMIT
    assert plan.channel_summary(rows, mask)["loss"] == result["distortion"]
    clean = plan.channel_summary(rows, [3] * 40)
    assert clean["rows"] == 31457280
    assert (
        clean["minimum_cosine"]
        == clean["mean_cosine"]
        == clean["tail_cosine"]
        == 1 - 100 / plan.COSINE_SCALE
    )
    assert clean["loss"] == plan.budgets.EXPERTS // 128 * 100


@pytest.mark.parametrize(
    "field,value",
    [
        ("rows", 1),
        ("total", 0),
        ("tail", 0),
        ("loss", 100),
        ("worst", False),
        ("zero_source", -1),
        ("below98", 1),
        ("below995", 1),
    ],
)
def test_refuse_inconsistent_aggregates(field, value):
    data = uniform(0, 1)
    data[field] = value
    with pytest.raises(ValueError):
        plan.validate_rows(data, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB10 comparison")
@pytest.mark.parametrize("k", [512, 2048])
def test_gpu_matches_reference_across_eight_expert_batches(k):
    generator = torch.Generator().manual_seed(k + 714)
    x = torch.randn(9, 256, k, generator=generator).bfloat16()
    y = (x.float() + 0.05 * torch.randn(x.shape, generator=generator)).bfloat16()
    x[0, 0].zero_()
    y[-1, -1].zero_()
    x[4, 7].zero_()
    y[4, 7].zero_()
    assert plan.row_score(x.cuda(), y.cuda()) == plan.row_score(x, y)
