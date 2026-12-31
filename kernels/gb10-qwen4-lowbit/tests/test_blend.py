"""Test mixed projection plans, exact byte accounting and cross-format routes."""

import itertools
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

import blend_plan as plan


def test_byte_limit():
    w3, p4 = [plan.footprint([x] * 40) for x in (0, 3)]
    assert w3["model_bytes"] == 24_907_762_936
    assert p4["model_bytes"] == 28_378_221_816
    assert plan.footprint([3] * 36 + [0] * 4)["resident_bytes"] > plan.LIMIT
    control = plan.footprint([3] * 35 + [0] * 5)
    assert control["resident_bytes"] <= plan.LIMIT
    assert control["constant_bytes"] == 512
    # One gate/up tensor has twice as many codes but four times as
    # many input-channel scales and only one dictionary.
    assert plan.matrix_bytes(0, 3) != 2 * plan.matrix_bytes(1, 3)
    with pytest.raises(ValueError):
        plan.select([[1] * 4] * 40, w3["model_bytes"] - 1)
    assert plan.select([[1] * 4] * 40) == [0] * 40
    scores = [[9, 7, 5, 1]] * 40
    assert plan.select(scores, p4["resident_bytes"]) == [3] * 40
    assert plan.select(scores, p4["resident_bytes"] - 1) != [3] * 40


@pytest.mark.parametrize("seed", [0, 5, 13])
def test_exact_frontier(seed):
    rows = [
        [(7 * j + i * i + seed * (j + 1) * (i + 3)) % 21 for j in range(4)]
        for i in range(5)
    ]
    expected = {}
    for mask in itertools.product(range(4), repeat=len(rows)):
        cost = sum(
            plan.matrix_bytes(j, b)
            for bits in plan.widths(mask + (0,) * 35)[:5]
            for j, b in enumerate(bits)
        )
        proposal = sum(row[j] for row, j in zip(rows, mask, strict=True)), mask
        expected[cost] = min(expected.get(cost, proposal), proposal)
    assert plan.frontier(rows) == expected
    assert len(expected) == 36


@pytest.mark.parametrize(
    "mask", [[0] * 39, [True] * 40, [1.0] * 40, [-1] * 40, [4] * 40, "1" * 40]
)
def test_bad_mask(mask):
    with pytest.raises(ValueError):
        plan.widths(mask)


def test_mix_metadata(kernel):
    cache = import_module(kernel.__name__ + ".cache")
    bits = plan.widths([0, 1, 2, 3] * 10)
    spec = {
        "plan": bits,
        "group": 32,
        "cyclic_group": 128,
        "compact": True,
        "ple_bits": 3,
        "dense": "hybrid",
    }
    cache._check_micro(spec, bits, blend=True)
    with pytest.raises(ValueError):
        cache._check_micro(spec, bits)
    for change in (
        {"group": 128},
        {"cyclic_group": 128.0},
        {"cyclic_group": 64},
        {"sign_code": "h16"},
        {"plan": [[2, 4]] * 40},
        {"plan": [[3, 3]] * 40},
        {"plan": [[4, 4]] * 40},
        {"dense": "extended"},
    ):
        with pytest.raises(ValueError):
            cache._check_micro(spec | change, change.get("plan", bits), blend=True)


def layer(mod, up, down):
    original = SimpleNamespace(
        config=SimpleNamespace(_experts_implementation="auto"),
        act_fn=torch.nn.functional.silu,
    )
    return mod.model.PackedExperts(original, up, down)


def test_all_buffers_before_placement(kernel):
    parts = []
    for pair in plan.widths([0, 1, 2, 3] * 10):
        pieces = []
        for j, (shape, b) in enumerate(
            zip(kernel.checks.PROJECTIONS, pair, strict=True)
        ):
            w = (
                kernel.microscale.Expert(shape, "meta")
                if b == 4
                else kernel.trellis.Expert(shape, 3, 128, "meta", cyclic=True)
            )
            assert w.nbytes == plan.matrix_bytes(j, b)
            pieces.append(w)
        parts.append(layer(kernel, *pieces))
    kernel.microscale.inspect(parts, native=False)
    with pytest.raises(ValueError):
        kernel.microscale.inspect(parts[:-1], native=False)
    with pytest.raises(ValueError):
        kernel.microscale.inspect([parts[0], *parts[:-1]], native=False)
    parts[-1].up.fragment_words = True
    with pytest.raises(ValueError):
        kernel.microscale.inspect(parts, native=False)
    assert not getattr(parts[0].up, "fragment_words", False)


@pytest.mark.parametrize("b", [3, 4])
def test_route(gb10, same, b):
    w3 = import_module(gb10.__name__ + ".w3")
    dev = torch.device("cuda", torch.cuda.current_device())
    op = []
    for bits, (m, k) in zip((b, 7 - b), ((1024, 2048), (2048, 512)), strict=True):
        if bits == 3:
            w = gb10.trellis.Expert((8, m, k), 3, 128, dev, cyclic=True)
            w.high.random_(-32768, 32768)
            w.low.random_(-32768, 32768)
            w.scale.uniform_(-0.03, 0.03)
            w.column.uniform_(0.25, 1.75)
        else:
            w = gb10.microscale.Expert((8, m, k), dev)
            w.low.random_(-(1 << 31), 1 << 31)
        op.append(w)
    block = layer(gb10, *op)
    runs = []
    for n in (1, 3, 8, 12, 13, 39):
        x = torch.randn(n, 2048, device=dev, dtype=torch.bfloat16)
        ids = torch.randn(n, 8, device=dev).argsort(1)
        g = torch.randn(n, 8, device=dev).softmax(-1).bfloat16()
        runs.append((x, ids, g, block(x, ids, g)))
    for w in op:
        if w.bits == 3:
            w3.transform(w)
        else:
            w.fragment_words = True
    block._storage = block._signature()
    for x, ids, g, expected in runs:
        same(expected, block(x, ids, g))
