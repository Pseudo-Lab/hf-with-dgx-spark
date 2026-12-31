"""Exercise proposal confidence boundaries, reuse, tail lengths and timing accounting."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accelerated
import greedy_check


def test_budget(kernel):
    advance = kernel.draft.branch
    for size in range(1, 6):
        assert advance(1.0, size, size) == size
        assert advance(0.35, size, size) == size
        assert advance(0.349999, size, size) == max(1, size - 1)
        assert advance(float("nan"), size, size) == max(1, size - 1)
        if size < 5:
            assert advance(0.8, size, 5) is None
            assert advance(0.79999, size, 5) == size
    for n, budget in [(0, 4), (1, 0), (3, 2), (5, 6)]:
        with pytest.raises(ValueError):
            advance(1.0, n, budget)
    for depth, auto in [(1, True), (4, False), (5, False), (True, False), (5, 1)]:
        with pytest.raises(ValueError):
            kernel.load_mtp(None, depth=depth, adaptive=auto)


@pytest.mark.parametrize(
    "scores,room,expected",
    [
        ([1.0] * 5, 20, 5),
        ([1.0] * 4, 5, 4),
        ([0.01], 4, 1),
        ([0.99, 0.25], 4, 1),
        ([0.96, 0.85, 0.9], 11, 3),
        ([1.0], 2, 1),
    ],
)
def test_draft_tail(kernel, scores, room, expected):
    inputs = []
    last = torch.zeros((1, 1), dtype=torch.long)

    def predict(take):
        inputs.append(take)
        last.fill_(100 + len(inputs))
        return torch.tensor(scores[len(inputs) - 1])

    stub = SimpleNamespace(
        depth=5,
        predict=predict,
        last=last,
        guesses=torch.empty((5, 1), dtype=torch.long),
    )
    ids, count = kernel.draft.Adaptive.propose(stub, 4, room)
    assert count == len(scores)
    assert inputs == [4] + [0] * (count - 1)
    assert ids.flatten().tolist() == list(range(101, 101 + expected))
    with pytest.raises(ValueError):
        kernel.draft.Adaptive.propose(stub, 1, 1)


def test_actual_proposals():
    runner = SimpleNamespace(
        checked=[4, 1, 2, 1], drafted=[4, 2, 3, 1], accepted=[3, 1, 0, 1]
    )
    row = accelerated.coverage(runner, 5, 11)
    row.update(output_tokens=11, projected=13)
    stats = greedy_check.coverage([row], 5, True)
    assert stats["blocks"] == 4 and stats["accepted"] == 5
    assert stats["verified_proposals"] == 8
    assert stats["proposals"] == 10
    for bad in (
        [],
        [[4, 4, 1], [1, 3, 2], [2, 3, 1]],
        [[4, 4, 1], [1, 2, 2], [2, 1, 1]],
        [[4, 4, 1], [1, 1, 1], [1, 1, 1], [2, 3, 1]],
    ):
        with pytest.raises(ValueError):
            greedy_check.coverage([dict(row, drafted=bad)], 5, True)
    del row["drafted"]
    with pytest.raises(ValueError):
        greedy_check.coverage([row], 5, True)


@pytest.mark.parametrize("widths", [(4, 8), (8, 4), (4, 4), (8, 8)])
def test_compress_mtp(kernel, widths):
    class Packed(torch.nn.Module):
        def __init__(self, tensor, *, bits):
            super().__init__()
            self.register_buffer("codes", tensor.clone())
            self.bits = bits
            self.eval()

    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.experts = torch.nn.Module()
    for i, name in enumerate(("q_proj", "o_proj", "k_proj", "v_proj")):
        setattr(layer.self_attn, name, torch.nn.Linear(4, i + 1, bias=False))
    for name in ("gate", "shared_expert", "shared_expert_gate"):
        setattr(layer.mlp, name, torch.nn.Linear(4, 4, bias=False))
    for key in ("gate_up_proj", "down_proj"):
        layer.mlp.experts.register_buffer(key, torch.randn(4, 2, 4))
    m = layer.mlp
    before = layer.state_dict()
    mod = SimpleNamespace(prepare_mtp_projection=Packed)
    kernel.draft._compress_mtp(layer, mod, widths)
    for name, part in (
        ("q_proj", layer.self_attn.q_proj),
        ("o_proj", layer.self_attn.o_proj),
    ):
        assert isinstance(part, Packed) and part.bits == widths[0]
        assert torch.equal(part.codes, before["self_attn." + name + ".weight"])
    for name, part in (
        ("gate_up_proj", layer.mlp.experts.up),
        ("down_proj", layer.mlp.experts.down),
    ):
        assert isinstance(part, Packed) and part.bits == widths[1]
        assert torch.equal(part.codes, before["mlp.experts." + name])
    assert layer.mlp.gate is m.gate
    assert layer.mlp.shared_expert is m.shared_expert
    assert layer.mlp.shared_expert_gate is m.shared_expert_gate
    for name in ("k_proj", "v_proj"):
        assert torch.equal(
            getattr(layer.self_attn, name).weight,
            before["self_attn." + name + ".weight"],
        )
    assert not any("gate_up_proj" in key for key in layer.state_dict())
    with pytest.raises(ValueError, match="one position"):
        layer.mlp(torch.empty(1, 2, 2048), None)
    with pytest.raises(ValueError, match="Packed MTP"):
        kernel.load_mtp(None, projection_bits=widths)


@pytest.mark.parametrize("bits", [4, (4,), (4, 8, 4), (4, 0), (True, 8), (8, 8.0)])
def test_bad_mtp_bits(kernel, bits):
    mod = SimpleNamespace(prepare_mtp_projection=object, BinaryDraft=object)
    with pytest.raises(ValueError, match="Packed MTP"):
        kernel.load_mtp(None, projection_bits=bits, binary=mod)


def test_wide_policy(kernel):
    advance = kernel.draft.branch
    for n in range(1, 8):
        assert advance(0.45, n, n, depth=7) == n
        assert advance(0.44999, n, n, depth=7) == max(1, n - 1)
        assert advance(1.0, n, n, depth=7) == n
        for invalid in (-1, 1.00001, float("nan"), float("inf")):
            assert advance(invalid, n, 7, depth=7) == max(1, n - 1)
        if n < 7:
            assert advance(0.74999, n, n + 1, depth=7) == n
            assert advance(0.75, n, n + 1, depth=7) is None
    for n, budget, depth in [(0, 1, 7), (1, 0, 7), (1, 6, 6), (1, 7, 5), (7, 8, 7)]:
        with pytest.raises(ValueError):
            advance(0.99, n, budget, depth=depth)


@pytest.mark.parametrize("room", range(2, 11))
def test_wide_budget(kernel, room):
    last = torch.zeros((1, 1), dtype=torch.long)
    inputs = []

    def predict(take):
        inputs.append(take)
        last.fill_(len(inputs))
        return torch.tensor(1.0)

    stub = SimpleNamespace(
        depth=7,
        last=last,
        predict=predict,
        guesses=torch.empty((7, 1), dtype=torch.long),
    )
    ids, count = kernel.draft.Adaptive.propose(stub, 8, room)
    assert count == min(room - 1, 7)
    assert inputs == [8] + [0] * (count - 1)
    assert ids.flatten().tolist() == list(range(1, count + 1))


def test_seven_is_not_always_parallel():
    runner = SimpleNamespace(checked=[6, 7], drafted=[7, 7], accepted=[6, 1])
    row = accelerated.coverage(runner, 7, 10)
    row.update(output_tokens=10, projected=15)
    out = greedy_check.coverage([row], 7, True, mtp_wide=True)
    assert out["proposals"] == 14 and out["verified_proposals"] == 13
    assert out["by_depth"] == [0, 0, 0, 0, 0, 1, 1]
    with pytest.raises(ValueError):
        greedy_check.coverage([row], 7, True)
    with pytest.raises(ValueError):
        greedy_check.coverage([row], 5, True, mtp_wide=True)
    with pytest.raises(ValueError):
        greedy_check.coverage([row | {"drafted": [[6, 6, 2]]}], 7, True, mtp_wide=True)


@pytest.mark.parametrize("depth,adaptive", [(5, True), (2, False)])
def test_thresholds_depth(kernel, depth, adaptive):
    with pytest.raises(ValueError, match="thresholds"):
        kernel.load_mtp(
            "unused", depth=depth, adaptive=adaptive, thresholds=(0.33, 0.6)
        )


def test_override_limits(kernel):
    cuts = [0.33, 0.6]
    result = kernel.draft._thresholds(cuts, 7, True)
    cuts[0] = 0.0
    assert result == (0.33, 0.6)
    limit = kernel.draft._decide
    for n in range(1, 8):
        assert limit(0.33, n, 7, *result) == n
        assert limit(0.329999, n, 7, *result) == max(1, n - 1)
        assert limit(0.599999, n, 7, *result) == n
        assert limit(0.6, n, 7, *result) == (None if n < 7 else 7)
        assert limit(1.0, n, n, *result) == n
        for v in (float("nan"), -1.0, float("inf"), 1.00001):
            assert limit(v, n, 7, *result) == max(1, n - 1)


@pytest.mark.parametrize(
    "choice,room,expected",
    [
        (None, 22, (1, 1)),
        ((0.33, 0.6), 22, (2, 2)),
        ((0.33, 0.6), 2, (1, 1)),
        ((0.0, 0.0), 22, (7, 7)),
        ((0.8, 0.9), 18, (1, 1)),
    ],
)
def test_cutoff_preserves_tail(kernel, choice, room, expected):
    scores = iter([0.7] * 7)
    stub = SimpleNamespace(
        depth=7,
        thresholds=choice,
        predict=lambda _: torch.tensor(next(scores)),
        last=torch.tensor([[991]]),
        guesses=torch.empty((15, 1), dtype=torch.long),
    )
    ids, steps = kernel.draft.Adaptive.propose(stub, 4, room)
    assert (ids.size(0), steps) == expected
    assert ids.tolist() == [[991]] * expected[0]
    assert stub.copied == 0
