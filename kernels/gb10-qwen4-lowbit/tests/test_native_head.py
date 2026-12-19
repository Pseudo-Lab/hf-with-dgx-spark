"""Bounds from packed target words, including exact INT8 products on GB10."""

from importlib import import_module
from pathlib import Path

import pytest
import torch


def test_grouped_error(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit.native_head import bounds

    g = torch.Generator().manual_seed(528)
    n = 48
    code = torch.randint(16, (n, 2048), generator=g)
    x = torch.randn(n, 2048, generator=g)
    scale = torch.randn(n, 64, generator=g).half() * 0.2
    bias = torch.randn(n, 64, generator=g).half()
    column = torch.randn(2048, generator=g).half()

    def handle(meta):
        return meta.view(-1, 16, 64).transpose(1, 2).contiguous()

    u = scale.double().repeat_interleave(32, 1)
    b = bias.double().repeat_interleave(32, 1)
    true = code * u + b
    raw = true * column.double()
    ref = raw.bfloat16()
    comp = code.view(-1, 16, 16, 8, 16).transpose(1, 2)
    low = (comp << (torch.arange(8).view(1, 1, 1, 8, 1) * 4)).sum(3).int().contiguous()
    out = bounds(low, handle(scale), handle(bias), column, ref)

    def norm(t):
        return t.square().sum(1).sqrt()

    mag = 15 * u.abs() + b.abs()
    error = norm(ref.double() - raw) + 5e-5 * (
        norm(ref.double()) + norm(mag * column.double())
    )
    size = norm(true) + 5e-5 * norm(mag)
    expected = (torch.stack([error, size], dim=1) * 1.01 + 1e-15).float()
    assert torch.equal(out, expected)
    assert (out[:, 0] >= norm(ref.double() - raw)).all()
    assert (out[:, 1] >= norm(true)).all()
    # Any decoded input is valid for the diagonal change of coordinates.
    v = column.double() * x.double()
    estimate = (v.view(n, 64, 32) * 37).round().clamp(-127, 127).view(n, 2048) / 37
    predicted = (true * estimate).sum(1)
    wanted = (ref.double() * x.double()).sum(1)
    limit = norm(x.double()) * out[:, 0] + norm(v - estimate) * out[:, 1]
    assert ((predicted - wanted).abs() <= limit).all()


def test_int8_tiles(gb10, same):
    api = import_module(gb10.__name__ + ".native_head")
    # Every activation group has scale 1. No rounding in these FP32 sums.
    with torch.inference_mode(False), torch.no_grad():
        w = api.affine_head.packing.Packed((97, 2560, 2048), 4, 32, "cuda")
        w.low.random_(-(1 << 31), 1 << 31)
        w.scale.random_(1, 3).mul_(1.0 / 16)
        w.bias.fill_(-0.5)
        w.column.fill_(1)
        gb10.lanes.transform(w)
    idx = api.NativeIndex(w)
    assert idx.nbytes == 1986560
    x = torch.randint(-127, 128, (8, 2048), device="cuda").bfloat16()
    x[:, ::32] = 127
    expected = gb10.lanes.gemv(x, w)
    for n in (1, 2, 3, 4, 5, 6, 7, 8):
        scores, rad = idx.filter(x[:n])
        same(scores.bfloat16(), expected[:n])
        assert rad.isfinite().all() and (rad > 0).all()
    for invalid in (x.T, x.cpu(), torch._neg_view(x), x.half()):
        with pytest.raises(ValueError):
            idx.filter(invalid)
    with pytest.raises(ValueError):
        idx.filter(x, wide=object())
    with pytest.raises(ValueError):
        idx.filter(torch.zeros(9, 2048, device="cuda", dtype=x.dtype))
    x[0, 0] = float("nan")
    x[1, 5] = float("inf")
    x[2, 7] = 2**34
    _, r = idx.filter(x)
    assert r[:3].isposinf().all() and r[3:].isfinite().all()
    w.bias[0, 0, 0] = 0
    assert not idx.fresh()
    with pytest.raises(ValueError):
        idx.filter(x)
