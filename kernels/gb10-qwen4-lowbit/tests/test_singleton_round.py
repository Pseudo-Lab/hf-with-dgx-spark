"""Subnormal ties must survive each GB10 prefill singleton dot product."""

from importlib import import_module

import pytest
import torch
import torch.nn.functional as F

SHAPES = ((1024, 2048), (2048, 512))


def ties(k):
    # The first four products in a single serial lane are 1, 1/2, -1
    # and 32768 units of 2^-149. FMA reaches 32769 instead of 32768.
    # Exercise both signs in the first and last panels.
    d = torch.device("cuda", torch.cuda.current_device())
    x = torch.zeros((8, k), dtype=torch.bfloat16, device=d)
    w = torch.full_like(x, 0.015625)
    for i in range(8):
        idx = [(i % 4) * (k // 4) + j * (16 if k != 512 else 1) for j in range(4)]
        w[i, idx] = w.new_tensor([2.0**-16, 2.0**-17, 2.0**-16, 0.5])
        sign = 1 if i < 4 else -1
        x[i, idx] = x.new_tensor([sign, sign, -sign, sign]) * 2.0**-133
    return x, w


def control(api, x, raw):
    n = len(x)
    ids = torch.arange(n, device=x.device)
    _, plan = api.kernels.schedule(ids)
    assert plan[2][0] == n
    y = F.grouped_mm(x, raw.transpose(1, 2), offs=plan[0][:n])
    return ids, plan, y


@pytest.mark.parametrize(("m", "k"), SHAPES)
def test_witness(gb10, same, m, k):
    x, weight = ties(k)
    raw = weight[:, None].expand(-1, m, -1).contiguous()
    ids, plan, y = control(gb10, x, raw)
    assert y[:4].view(torch.int16).eq(1).all()
    assert y[4:].view(torch.int16).eq(-32767).all()
    same(gb10.kernels.grouped(x, raw, plan), y)
    same(gb10.kernels.grouped(x, gb10.lossless.encode(raw), plan), y)
    binding = gb10.front.qualify(x.device)
    assert binding is not None
    exp = import_module(gb10.__name__ + ".exponent")
    for paired, vectorized in ((False, False), (True, False), (True, True)):
        obj = exp.Exponents(raw, binding, paired=paired, vectorized=vectorized)
        same(gb10.kernels.grouped(x, obj, plan), y)

    obj = gb10.trellis.Expert((256, m, k), 3, 128, x.device, cyclic=True)
    obj.low.zero_()
    obj.high.zero_()
    obj.scale.fill_(1)
    obj.column.fill_(1)
    obj.column[:8].copy_(weight)
    # A book can be shared, so do not change its values in place.
    obj.bias = torch.ones_like(obj.bias)
    import_module(gb10.__name__ + ".w3").transform(obj)
    same(import_module(gb10.__name__ + ".tc_matrix").reference(obj, 0, 8), raw)
    same(gb10.kernels.grouped(x, obj, plan), y)
    front = gb10.front
    with (
        front.active(binding, ids.repeat(2).view(1, 16)),
        front.w3_single_down(),
        front.observe() as launches,
    ):
        ctx = front._PROMPTS.set((17, 17))
        try:
            same(gb10.kernels.grouped(x, obj, plan), y)
        finally:
            front._PROMPTS.reset(ctx)
        assert launches == ["w3_one_up" if k == 2048 else "w3_one_down"]


@pytest.mark.parametrize(("m", "k"), ((4096, 2048), (2048, 4096)))
def test_dense_lossless(gb10, same, m, k):
    x, weight = ties(k)
    raw = weight[0:1].expand(m, -1).contiguous()
    packed = gb10.lossless.encode(raw.view(gb10.dense.tiled(m, k)))
    for v in (x[:1], x[4:5]):
        ref = F.linear(v, raw)
        assert ref.abs().view(torch.int16).eq(1).all()
        same(gb10.dense.gemv(v, packed), ref)


@pytest.mark.parametrize(("m", "k"), SHAPES)
def test_underflow(gb10, same, m, k):
    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(67876)
    raw = (torch.randn((8, m, k), device=dev, generator=gen) * 0.025).bfloat16()
    binding = gb10.front.qualify(dev)
    exp = import_module(gb10.__name__ + ".exponent")
    coded = exp.Exponents(raw, binding, paired=True, vectorized=True)
    for scale in (
        0,
        -114,
        -116,
        -118,
        -120,
        -122,
        -124,
        -126,
        -128,
        -130,
        -131,
        -132,
        -133,
    ):
        x = (torch.randn((8, k), device=dev, generator=gen) * 2.0**scale).bfloat16()
        _, plan, y = control(gb10, x, raw)
        for w in (raw, coded):
            same(gb10.kernels.grouped(x, w, plan), y)
