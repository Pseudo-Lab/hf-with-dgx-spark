"""Ordered byte projection tests including every finite positive FP16 scale."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch


def test_all_rounding_boundaries():
    q = torch.arange(-128, 128, dtype=torch.int32).view(1, -1)
    u = (0x47000000 | ((q + 128) << 8)).view(torch.float32)
    assert torch.equal(u, q + 32896.0)
    s = (
        torch.arange(1, 0x7C00, dtype=torch.int16)
        .view(torch.float16)
        .view(-1, 1)
        .float()
    )
    bias = -32896.0 * s
    assert torch.equal(bias.double(), -32896.0 * s.double())
    # An ordinary FP32 multiply followed by add may round in between.
    ref = q.float() * s
    assert ((u * s + bias).bfloat16() != ref.bfloat16()).any()
    # All intermediate significands fit in binary64. Round once like fma.rn.
    got = (u.double() * s.double() + bias.double()).float()
    assert torch.equal(got.view(torch.int32), ref.view(torch.int32))
    assert torch.equal(
        got.bfloat16().view(torch.int16), ref.bfloat16().view(torch.int16)
    )


def test_plans(kernel):
    op = import_module(kernel.__name__ + ".byteproj")
    assert len(set(op.NAMES)) == len(op.PLANS)
    for (k, n), (width, size, warps) in op.PLANS.items():
        assert k in (2048, 4096) and 1 <= n <= width <= 8
        assert warps in (1, 2, 4, 8) and size in (1, 2, 8)
        assert (n == width) if size == 1 else (width % 2 == 0 and n + (n % 2) == width)
        assert op.supports(torch.empty((n, 1, k)))
    for n in (0, 9, 16):
        assert not op.supports(torch.empty((n, 1, 2048)))
    with pytest.raises(ValueError, match="qualified"):
        op.project(None, torch.ones(1, 2048), None)
    with pytest.raises(ValueError, match="attention"):
        op.project(None, torch.ones(2, 1024), None)


@pytest.mark.parametrize(
    "changes",
    [
        {"engine": "classic"},
        {"engine": "stream", "batch_size": 2},
        {"engine": "stream", "profile": "lossless-plus"},
        {"engine": "stream", "rust_int8": True},
    ],
)
def test_profile_checks(kernel, changes):
    import generate

    with pytest.raises(ValueError, match="Rust INT8"):
        generate.options(
            kernel,
            SimpleNamespace(_gb10_dense="extended"),
            SimpleNamespace(rust_byte_attn=True, **changes),
        )


def test_stream_dispatch(kernel):
    target = import_module(kernel.__name__ + ".target")
    op = target.byteproj
    x = torch.empty((9, 1, 4096))
    obj = SimpleNamespace(rust_byte_attn=True, rust_int8=False, front=object())
    w = SimpleNamespace(packed=object())
    from unittest.mock import patch

    with (
        patch.object(op, "project") as pure,
        patch.object(target, "_linear") as fallback,
    ):
        for n in range(1, 10):
            out = target._attention(obj, w, x[:n])
            assert out is (
                pure.return_value if (4096, n) in op.PLANS else fallback.return_value
            )


def matrix(mod, shape, device):
    w = mod.symmetric.Symmetric(shape, device)
    w.low.random_(-128, 128)
    w.scale.uniform_(0.0001, 0.1)
    mod.symmetric.transform(w, fragments=False)
    return w


def test_captured(gb10, same):
    from cuda.bindings import driver as cu

    device = torch.device("cuda", torch.cuda.current_device())
    op = import_module(gb10.__name__ + ".byteproj")
    bind = gb10.front.qualify(device)
    assert op._check(int(cu.cuCtxGetCurrent()[1]), device.index)
    for k in (2048, 4096):
        shapes = (op.signed.Q, op.signed.Z) if k == 2048 else (op.signed.OUT,)
        weights = [matrix(op, shape, device) for shape in shapes]
        x = torch.randn(8, 1, k, dtype=torch.bfloat16, device=device)
        for n in range(1, 9):
            if (k, n) not in op.PLANS:
                continue
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = op.project(bind, x[:n], *weights)
            ys = out if k == 2048 else (out,)
            for _ in range(2):
                x.normal_()
                for y in ys:
                    y.fill_(float("nan"))
                graph.replay()
                for y, w in zip(ys, weights, strict=True):
                    dense = w.reference().view(-1, k)
                    gold = torch.cat(
                        [torch.nn.functional.linear(z, dense) for z in x[:n].split(1)]
                    )
                    same(y, gold)
            del ys, out, graph
        with pytest.raises(ValueError):
            if len(weights) == 1:
                op.project(bind, x, weights[0], weights[0])
            else:
                op.project(bind, x, weights[0])


def test_all_device_products(gb10, same):
    # Use 8 basis vectors to read the eight lane-local coefficients of the
    # first 128-column group. Each successive 32 rows cover all 256 bytes.
    device = torch.device("cuda", torch.cuda.current_device())
    op = import_module(gb10.__name__ + ".byteproj")
    bind = gb10.front.qualify(device)
    widths = [n for k, n in op.PLANS if k == 2048 and n == 8]
    assert widths
    q, z = (
        op.symmetric.Symmetric(shape, device) for shape in (op.signed.Q, op.signed.Z)
    )
    x = torch.zeros((8, 2048), device=device, dtype=torch.bfloat16)
    x[:, :128:16].copy_(torch.eye(8, device=device, dtype=x.dtype))
    size = 8192 + 4096
    idx = torch.arange(size, device=device, dtype=torch.int32)
    codes = (
        idx[:, None] % 32 * 8 + torch.arange(8, device=device, dtype=torch.int32) - 128
    ).to(torch.int8)
    for w, values in zip((q, z), codes.split([8192, 4096]), strict=True):
        w.low.zero_()
        w.scale.fill_(1.0)
        w.low.view(-1, 2048)[:, :128:16].copy_(values)
        op.symmetric.transform(w, fragments=False)
    seen = 0
    for start in range(1, 0x7C00, size // 32):
        scale = (
            (idx // 32 + start).clamp_max(0x7BFF).to(torch.int16).view(torch.float16)
        )
        for w, values in zip((q, z), scale.split([8192, 4096]), strict=True):
            w.scale.view(-1, 16, 16)[:, 0, :].copy_(values.view(-1, 16))
        ya, yb = op.project(bind, x, q, z)
        expected = (codes.float() * scale[:, None].float()).bfloat16()
        same(torch.cat((ya, yb), -1).T, expected)
        seen += min(0x7C00 - start, size // 32) * 256
    assert seen == 8126208
