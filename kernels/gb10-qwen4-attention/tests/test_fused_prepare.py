"""Exact intermediate results, branch guards and fallback for Rust DeltaNet."""

from contextlib import nullcontext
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


@pytest.mark.parametrize(
    "n", [256, 257, 319, 320, 321, 847, 1025, 2049, 8154, 8193, 8195, 16676, 32768]
)
@torch.inference_mode()
@pytest.mark.parametrize(
    "inline,panels",
    [(False, False), (True, False), (False, True)],
    ids=("external", "inline", "panels"),
)
def test_exact(n, kernel, gb10, same, inline, panels):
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
    name = (
        "fused_delta_panels"
        if panels
        else "fused_delta_inline"
        if inline
        else "fused_delta_prepare"
    )
    with kernel.fused_delta_prepare(inline_decay=inline, panels=panels) as seen:
        got = p._prepare(*inputs, None)
    assert seen == {name: 1} and got[-1] == n
    for a, b in zip(got[:-1], ref[:-1], strict=True):
        same(a, b)
    for b in got[2:4]:
        assert b.transpose(-2, -1).is_contiguous()
    del ref
    with (
        kernel.fused_delta_prepare(inline_decay=inline, panels=panels) as seen,
        patch.object(p, "_multipliers", side_effect=AssertionError("external decay"))
        if inline or panels
        else nullcontext(),
        patch.object(
            p, "_separate", side_effect=AssertionError("unexpected reference")
        ),
    ):
        again = p._prepare(*inputs, None)
    assert seen == {name: 1}
    for a, b in zip(got[:-1], again[:-1], strict=True):
        same(a, b)
    for a, b in zip(before, inputs, strict=True):
        same(a, b)
    assert f._plan.get() is None


@torch.inference_mode()
@pytest.mark.parametrize(
    "inline,panels",
    [(False, False), (True, False), (False, True)],
    ids=("external", "inline", "panels"),
)
def test_fallback(kernel, gb10, same, monkeypatch, inline, panels):
    f = kernel.fused
    p = gb10.prefill
    x = data(257, "cuda")
    ref = p._prepare(*x, None)
    with kernel.fused_delta_prepare(inline_decay=inline, panels=panels) as hits:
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
@pytest.mark.parametrize(
    "inline,panels",
    [(False, False), (True, False), (False, True)],
    ids=("external", "inline", "panels"),
)
def test_full_state(kernel, gb10, same, n, inline, panels):
    q, k, v, g, b = data(n, "cuda")
    state = torch.randn(1, 32, 128, 128, device=q.device)
    original = state.clone()
    p = gb10.prefill
    with p.prompt.observe(equations=False):
        inputs = p._prepare(q, k, v, g, b, state)
    ref = p._loop(*inputs)
    name = (
        "fused_delta_panels"
        if panels
        else "fused_delta_inline"
        if inline
        else "fused_delta_prepare"
    )
    with (
        kernel.fused_delta_prepare(inline_decay=inline, panels=panels) as pre,
        kernel.rust_scan() as scan,
    ):
        y, last = p._chunk(q, k, v, g, b, state)
    assert pre == {name: 1} and scan == {"delta_scan": 1}
    same(y, ref[0])
    same(last, ref[1])
    same(state, original)


def test_inline_scope(kernel):
    f = kernel.fused
    with kernel.fused_delta_prepare(inline_decay=True) as calls:
        assert f._inline.get() and f._plan.get() is calls
        assert not Context().run(f._inline.get)
        with pytest.raises(RuntimeError), kernel.fused_delta_prepare():
            assert not f._inline.get()
            raise RuntimeError("restore")
        assert f._inline.get()
        with kernel.fused_delta_prepare(False, inline_decay=True):
            assert f._plan.get() is None and not f._inline.get()
        assert f._inline.get()
    assert not f._inline.get()
    with kernel.fused_delta_prepare(panels=True) as calls:
        assert f._panels.get() and f._inline.get() and not Context().run(f._panels.get)
        with kernel.fused_delta_prepare(False, panels=True):
            assert not f._panels.get() and not f._inline.get()
        with pytest.raises(RuntimeError), kernel.fused_delta_prepare(inline_decay=True):
            assert not f._panels.get() and f._inline.get()
            raise RuntimeError("restore")
        assert f._panels.get() and f._plan.get() is calls
    assert not f._panels.get() and not f._inline.get()
    for v in (1, "on", None):
        with pytest.raises(TypeError), kernel.fused_delta_prepare(panels=v):
            pass
        with pytest.raises(TypeError), kernel.fused_delta_prepare(inline_decay=v):
            pass


@torch.inference_mode()
@pytest.mark.parametrize("panels", [False, True])
def test_inline_cumulative(kernel, gb10, same, panels):
    p = gb10.prefill
    x = data(257, "cuda")
    f = kernel.fused
    cum = p._cumulative(x[3])
    raw = torch.empty(cum.numel() + 1, device=cum.device)
    cum = raw[1:].view_as(cum).copy_(cum)
    # The only new input is scalar FP32, including a legal storage offset.
    with kernel.fused_delta_prepare():
        ref = f.prepare(*x, cum)
    with kernel.fused_delta_prepare(inline_decay=True, panels=panels) as calls:
        out = f.prepare(*x, cum)
        for v in (
            cum.double(),
            cum[..., ::2],
            torch._neg_view(cum),
            cum.transpose(-1, -2),
        ):
            assert f.prepare(*x, v) is None
    assert calls == {("fused_delta_panels" if panels else "fused_delta_inline"): 1}
    for a, b in zip(out, ref, strict=True):
        same(a, b)


@torch.inference_mode()
def test_exp_non_nan(kernel, gb10):
    """All finite IEEE binary32 inputs and both infinities, viewed as bytes."""
    mem = kernel.fused.membership
    device = torch.device("cuda", torch.cuda.current_device())
    torch.zeros(1, device=device)
    fn = mem._loaded(device)["delta_exp_bits"]
    step = 1 << 24
    seen = 0
    for sign in (0, -(1 << 31)):
        for start in range(0, 0x7F800001, step):
            codes = torch.arange(step, device=device, dtype=torch.int32)
            codes.add_(sign + start)
            values = codes.view(torch.float32)
            expected = values.exp()
            actual = torch.empty_like(values)
            mem._launch(fn, step // 256, 256, values, actual)
            size = min(step, 0x7F800001 - start)
            assert torch.equal(
                actual[:size].view(torch.int32), expected[:size].view(torch.int32)
            ), (sign, start)
            seen += size
    assert seen == 4278190082
    print("bitwise exp", seen)
