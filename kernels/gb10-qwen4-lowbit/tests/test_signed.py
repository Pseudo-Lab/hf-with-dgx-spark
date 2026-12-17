"""Bit tests for signed-byte dense projections on the compressed verifier."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch


def test_input_check(kernel):
    import generate

    mod = import_module(kernel.__name__ + ".signed")
    assert len(set(mod.NAMES)) == len(mod.PLANS)
    for (k, width), (warps, size) in mod.PLANS.items():
        assert k in (2048, 4096) and width in (1, *range(2, 17, 2))
        assert warps in (1, 2, 4, 8)
        assert size == 1 if width == 1 else size in (2, 8)
        assert mod.supports(torch.empty(width, 1, k))
    assert not mod.supports(torch.empty(17, 2048))
    with pytest.raises(ValueError, match="qualified"):
        mod.project(None, torch.zeros(1, 2048), None)
    with pytest.raises(ValueError, match="lane"):
        mod._validate(None, mod.Q, torch.device("cpu"))
    for bad in (
        {"engine": "classic"},
        {"engine": "stream", "batch_size": 2},
        {"engine": "stream", "profile": "lossless-plus"},
    ):
        with pytest.raises(ValueError, match="Rust INT8"):
            generate.options(
                kernel,
                SimpleNamespace(_gb10_dense="extended"),
                SimpleNamespace(rust_int8=True, **bad),
            )


def test_bias_math():
    # [-128,127] + 384 has at most 9 bits. Products need at most 20 bits
    # including the significand of a binary16 scale. Compare signed zeros too.
    q = torch.arange(-128, 128, dtype=torch.float32)
    scales = (
        torch.arange(1, 0x7C00, dtype=torch.int16).view(torch.float16).float()[:, None]
    )
    shifted = (((q + 128).int() << 15) | 0x43800000).view(torch.float32)
    assert torch.equal(shifted, q + 384)
    decoded = torch.addcmul(-384 * scales, shifted, scales)
    assert torch.equal(decoded.view(torch.int32), (q * scales).view(torch.int32))


def test_lane_order(kernel, same):
    mod = import_module(kernel.__name__ + ".signed")
    w = mod.symmetric.Symmetric((2, 16, 512), torch.device("cpu"))
    w.low.random_(-128, 128)
    w.scale.uniform_(0.001, 0.25)
    original, scales = w.low.clone(), w.scale.clone()
    mod.symmetric.transform(w, fragments=False)
    a, b = mod.pack(w.low, w.scale, 512)
    same(
        a.bitwise_xor(-128),
        original.view(-1, 8, 2, 2, 4, 4, 16).permute(0, 1, 3, 2, 6, 4, 5),
    )
    same(b.view_as(scales), scales)
    same(
        w.reference(),
        (original.view(-1, 128).float() * scales.reshape(-1, 1).float())
        .view_as(original)
        .bfloat16(),
    )


def test_signed(gb10, same):
    mod = import_module(gb10.__name__ + ".signed")
    device = torch.device("cuda", torch.cuda.current_device())
    b = gb10.front.qualify(device)
    from cuda.bindings import driver as cu

    assert mod._check(int(cu.cuCtxGetCurrent()[1]), device.index)

    def matrix(shape):
        w = mod.symmetric.Symmetric(shape, device)
        w.low.random_(-128, 128)
        w.scale.uniform_(0.001, 0.3)
        mod.symmetric.transform(w, fragments=False)
        return w

    q, z, out = map(matrix, (mod.Q, mod.Z, mod.OUT))
    pq, pz, po = (mod.Matrix(w, w.shape, device) for w in (q, z, out))
    for k, w in ((2048, q), (4096, out)):
        x = torch.randn(16, 1, k, device=device, dtype=torch.bfloat16)
        x[1] = x[0].neg()
        x[2].fill_(-0.0)
        x[3, 0, ::16] *= 2**16
        ref = w.reference().view(-1, k)
        expected = torch.cat([torch.nn.functional.linear(t, ref) for t in x.split(1)])
        for n in range(1, 17):
            if mod.supports(x[:n]):
                if k == 2048:
                    got, c = mod.project(b, x[:n], pq, pz)
                    same(c, mod.pairs.project(b, x[:n], z))
                else:
                    got = mod.project(b, x[:n], po)
                same(got, expected[:n])
    with pytest.raises(ValueError, match="lane"):
        mod._validate(z, mod.Q, device)
    with pytest.raises(ValueError, match="qualified"):
        mod.project(b, x.view(16, 4096).t().contiguous().t(), po)
    po.low.zero_()
    assert not po.ready()
    with pytest.raises(ValueError, match="Stale"):
        mod.project(b, x[:4], po)
