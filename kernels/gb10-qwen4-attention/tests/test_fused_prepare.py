"""Exact intermediate results, branch guards and fallback for Rust DeltaNet."""

from contextvars import Context
from unittest.mock import patch

import pytest
import torch


def test_scope(kernel):
    active = kernel.fused._plan
    assert active.get() is None
    with kernel.fused_delta_prepare() as outer:
        assert active.get() is outer and Context().run(active.get) is None
        with kernel.fused_delta_prepare(False):
            assert active.get() is None
        with pytest.raises(RuntimeError), kernel.fused_delta_prepare() as inner:
            assert inner is not outer and active.get() is inner
            raise RuntimeError()
        assert active.get() is outer
    assert active.get() is None
    for flag in (None, 0, 1, "on"):
        with pytest.raises(TypeError), kernel.fused_delta_prepare(flag):
            pass


def data(n, device, *, shift=0):
    bf = torch.bfloat16
    raw = torch.randn(8192 * n + shift, device=device, dtype=bf)[shift:].view(
        1, n, 8192
    )
    q, k, v = (part.view(1, n, -1, 128) for part in raw.split((2048, 2048, 4096), -1))
    g = -torch.rand(1, n, 32, device=device)
    beta = torch.rand(1, n, 32, device=device, dtype=bf)
    return q, k, v, g, beta


def test_layout(kernel):
    f = kernel.fused._raw
    q, k, v, g, beta = data(257, "cpu")
    assert f(q, k, v, g, beta)
    assert not f(*data(255, "cpu"))
    assert not f(*data(257, "cpu", shift=1))
    assert not f(q.contiguous(), k, v, g, beta)
    assert not f(q, k.transpose(-2, -1), v, g, beta)
    assert not f(q, k, v.float(), g, beta)
    assert not f(q, k, v, g, torch._neg_view(beta))
    assert not f(q, k, v, g.to(beta.dtype), beta)


@pytest.mark.parametrize("n", [256, 257, 319, 320, 321, 847, 1025, 2049, 8193, 32768])
@torch.inference_mode()
def test_exact(n, kernel, gb10, same):
    f = kernel.fused
    p = gb10.prefill
    inputs = data(n, "cuda")
    q, k, v, g, beta = inputs
    q[:, ::17].fill_(-0.0)
    k[:, ::3].mul_(2**-61)
    k[:, 1::5].mul_(2**36)
    v[:, ::7].mul_(2**-122)
    beta[:, ::11].fill_(-0.0)
    g[:, ::2] *= 24
    before = [t.clone() for t in inputs]
    with p.prompt.observe(equations=False):
        ref = p._prepare(*inputs, None)
    with kernel.fused_delta_prepare() as seen:
        got = p._prepare(*inputs, None)
    assert seen == {"fused_delta_prepare": 1} and got[-1] == n
    for a, b in zip(got[:-1], ref[:-1], strict=True):
        same(a, b)
    for b in got[2:4]:
        assert b.transpose(-2, -1).is_contiguous()
    del ref
    with (
        kernel.fused_delta_prepare() as seen,
        patch.object(
            p, "_separate", side_effect=AssertionError("unexpected reference")
        ),
    ):
        again = p._prepare(*inputs, None)
    assert seen == {"fused_delta_prepare": 1}
    for a, b in zip(got[:-1], again[:-1], strict=True):
        same(a, b)
    for a, b in zip(before, inputs, strict=True):
        same(a, b)
    assert f._plan.get() is None


@torch.inference_mode()
def test_fallback(kernel, gb10, same, monkeypatch):
    f = kernel.fused
    p = gb10.prefill
    x = data(257, "cuda")
    ref = p._prepare(*x, None)
    with kernel.fused_delta_prepare() as hits:
        with patch.object(f, "qualified", return_value=False):
            got = p._prepare(*x, None)
        for a, b in zip(got[:-1], ref[:-1], strict=True):
            same(a, b)
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            assert f.prepare(*x, None) is None
        with patch.object(
            torch, "are_deterministic_algorithms_enabled", return_value=True
        ):
            assert f.prepare(*x, None) is None
        with patch.object(f.membership, "_loaded", return_value=None):
            assert f.prepare(*x, None) is None
        with p.prompt.observe():
            assert f.prepare(*x, None) is None
        monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
        assert f.prepare(*x, None) is None
        assert not hits


@torch.inference_mode()
@pytest.mark.parametrize("n", [257, 1025, 2049])
def test_full_state(kernel, gb10, same, n):
    q, k, v, g, b = data(n, "cuda")
    state = torch.randn(1, 32, 128, 128, device=q.device)
    original = state.clone()
    p = gb10.prefill
    with p.prompt.observe(equations=False):
        inputs = p._prepare(q, k, v, g, b, state)
    ref = p._loop(*inputs)
    with kernel.fused_delta_prepare() as pre, kernel.rust_scan() as scan:
        y, last = p._chunk(q, k, v, g, b, state)
    assert pre == {"fused_delta_prepare": 1} and scan == {"delta_scan": 1}
    same(y, ref[0])
    same(last, ref[1])
    same(state, original)
