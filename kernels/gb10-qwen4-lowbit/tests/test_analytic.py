"""The uncalibrated correction sees only checkpoint tensors."""

import itertools
import math

import pytest
import torch


def test_cross_moments(kernel):
    # Integrate the fourth moment of all pairs, not just equal features.
    points = ((0.0, 2 / 3), (-math.sqrt(3), 1 / 6), (math.sqrt(3), 1 / 6))
    gen = torch.Generator().manual_seed(531)
    a, b = [torch.randn(2, 10, 3, generator=gen, dtype=torch.float64) for _ in range(2)]
    ref = torch.zeros(2, 5, 5, dtype=torch.float64)
    for row in itertools.product(points, repeat=3):
        z = torch.tensor([q[0] for q in row], dtype=a.dtype)
        x, y = (a @ z).chunk(2, -1)
        u, v = (b @ z).chunk(2, -1)
        ref += (x * y)[..., None] * (u * v)[:, None, :] * math.prod(q[1] for q in row)
    act = kernel.loader.analytic.moment(a, b)
    # This quadrature uses irrational nodes and FP64 arithmetic.
    assert torch.max((act - ref).abs()).item() < 1e-10


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_fixed_size_correction(gb10, same, bits):
    api = gb10.loader.analytic
    up = torch.randn(9, 256, 128, device="cuda", dtype=torch.bfloat16)
    down = torch.randn(9, 128, 128, device="cuda", dtype=torch.bfloat16)
    prior = torch.rand(9, 128, device="cuda") + 0.1
    g = gb10.pack(up, bits, group=64, compact=True, prior=prior)
    d = gb10.pack(down, bits, group=64, compact=True)
    size = d.nbytes
    grid = tuple(t.clone() for t in (d.scale, d.bias, d.column))
    before = d.reference()
    ref, old, new, improved, changed = api.refine(up, down, g, d, prior, stats=True)
    assert ref > 0 and old > new >= 0 and improved > 0 and changed > 0
    assert d.nbytes == size
    for a, b in zip(grid, (d.scale, d.bias, d.column), strict=True):
        same(a, b)
    assert not torch.equal(d.reference(), before)
    same(d.reference(), gb10.kernels.unpack(d))
    with pytest.raises(ValueError):
        api.refine(up, down, g, d, prior[:1])
    with pytest.raises(ValueError):
        api.refine(up, down, g, d, prior, rounds=0)
    gb10.kernels.fragments.transform(d)
    with pytest.raises(ValueError):
        api.refine(up, down, g, d, prior)
