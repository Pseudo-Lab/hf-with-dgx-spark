"""The independent audit must reject inactive paths and changes outside the codes."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import signed_weights as measure
import signed_weights_check as check


@pytest.mark.parametrize("profile", check.plans.SIGNED)
def test_signed_count(profile):
    base = check.plans.SIGNED[profile]
    fixture = check.ev.read(
        Path(check.plans.__file__).parent / "fixtures" / "trellis.json"
    )["choices"][base]
    bits = [list(map(int, pair)) for pair in fixture["expert_pairs"]]
    spec = list(
        check.specs(
            {"bits": bits, "group": fixture["group"], "ple_bits": fixture["table_bits"]}
        )
    )
    assert len([s for s in spec if s[1] == "ple"]) == 128
    assert sum(s[3] for s in spec if s[1] == "ple") == 20_480_458_752
    assert sum(s[3] for s in spec if s[1] != "ple") == sum(
        256 * 2048 * (1024 * (u < 4) + 512 * (d < 4)) for u, d in bits
    )
    if profile != "signed-4":
        assert len(spec) == 208
        assert sum(s[3] for s in spec) == check.budgets.PLE + check.budgets.EXPERTS


def test_weight_scan():
    original = (
        torch.arange(512, dtype=torch.float32).remainder(128).bfloat16().view(4, 128)
    )
    prior = torch.ones((4, 1))
    prior[2] = 0
    old = original + 16
    new = original.clone()
    new[-1] = old[-1]
    before = torch.ones((4,), dtype=torch.float16)
    after = torch.tensor([1, -1, 1, 1], dtype=torch.float16)
    parts = [
        (original[:2], old[:2], new[:2], prior[:2]),
        (original[2:], old[2:], new[2:], prior[2:]),
    ]
    record = measure.score(parts, 1, "down", 3, 128, before, after)
    spec = (1, "down", 3, 512, 128)
    check.validate_row(record, spec)
    assert record["improved"] == 2 and record["tied"] == 2 and record["negative"] == 1
    assert record["original"] == 3 * 128 * 16**2 and record["signed"] == 128 * 16**2
    for edit in (
        {"worse": 1},
        {"tied": 3},
        {"negative": 3},
        {"improved": 2.0},
        {"bits": 2},
        {"group": 64},
        {"signed": record["original"] + 1},
        {"energy": float("inf")},
        {"original": float("nan")},
    ):
        with pytest.raises(ValueError):
            check.validate_row(record | edit, spec)
    with pytest.raises(ValueError):
        measure.score(parts, 1, "down", 3, 128, after, before)
    with pytest.raises(ValueError):
        measure.score(parts, 1, "down", 3, 128, before[:3], after[:3])


@pytest.mark.parametrize("bits", (2, 3))
def test_cache_boundary(kernel, bits):
    from copy import deepcopy

    tc = kernel.trellis
    a = torch.nn.Module()
    a.table = tc.Table(8, bits, "cpu")
    a.expert = tc.Expert((1, 16, 128), bits, 128, "cpu")
    for name, t in a.named_buffers():
        if name not in ("table.centroids", "expert.bias"):
            t.zero_()
    a.register_buffer("other", torch.ones(9, dtype=torch.bfloat16))
    b = deepcopy(a)
    b.table.scale.neg_()
    b.expert.scale.fill_(-2.0)
    b.expert.low.fill_(1)
    size = measure.fixed(kernel, a, b)
    assert size == sum(
        x.nbytes for x in (a.table.centroids, a.expert.column, a.expert.bias, a.other)
    )
    for value in (b.other, b.expert.column, b.table.centroids, b.expert.bias):
        original = value.clone()
        value.flatten()[0] += 1
        with pytest.raises(ValueError):
            measure.fixed(kernel, a, b)
        value.copy_(original)
