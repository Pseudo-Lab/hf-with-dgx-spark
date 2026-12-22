"""Optional CUDA Rust preparation for one contiguous, long Gated DeltaNet stream."""

import os
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from . import membership, prompt, triangle
from .checks import qualified
from .runtime import supported, tensor

_NAME = "fused_delta_prepare"
_INLINE = "fused_delta_inline"
_PANELS = "fused_delta_panels"
_panels = ContextVar("gb10_delta_panels", default=False)
_inline = ContextVar("gb10_inline_decay", default=False)
_plan = ContextVar("gb10_fused_delta_prepare", default=None)

_record = ContextVar("gb10_fused_delta_record", default=None)


@contextmanager
def _capture_prepare(n, device):
    """Admit one warmed length during a private Qwen4 prefill capture."""
    if (
        type(n) is not int
        or not 256 <= n <= 2048
        or _record.get() is not None
        or torch.cuda.is_current_stream_capturing()
        or not prompt._capturing_equations.get()
    ):
        raise ValueError("Expected an owned 256..2048 prefill recording")
    hits = Counter()
    token = _record.set((n, device, hits))
    try:
        yield hits
    finally:
        _record.reset(token)


def _recordable(q):
    if not torch.cuda.is_current_stream_capturing():
        return True
    record = _record.get()
    return (
        record is not None
        and record[0] == q.size(1)
        and record[1] == q.device
        and prompt._capturing_equations.get()
    )


@contextmanager
def fused_delta_prepare(enabled=True, *, inline_decay=False, panels=False):
    """Fuse input normalization, the two inner products and triangular solves.

    Count actual dispatches in this context. The independent rust_scan
    option controls the following state recurrence. Unsupported inputs
    continue to use the ordinary prefill path. With inline_decay=True the
    kernel computes the three decay factors from the same FP32 cumulative
    sums using CUDA libdevice, without separate multiplier allocations.
    panels=True implies inline decay and stages four 32-column key panels
    in the same shared allocation. Qualification is separate for each entry.
    """
    if type(panels) is not bool:
        raise TypeError("panels must be bool")
    if type(enabled) is not bool or type(inline_decay) is not bool:
        raise TypeError("enabled and inline_decay must be bool")
    calls = Counter()
    token = _plan.set(calls if enabled else None)
    mode = _inline.set(enabled and (inline_decay or panels))
    panel = _panels.set(enabled and panels)
    try:
        yield calls
    finally:
        _panels.reset(panel)
        _inline.reset(mode)
        _plan.reset(token)


def _raw(q, k, v, g, beta):
    # Outer prefill also accepts [batch,channel,tokens] convolution storage.
    # The 8-byte vector reads here require channel-last with stride 8192.
    if q.ndim != 4:
        return False
    n, device = q.size(1), q.device
    return (
        256 <= n <= 32768
        and all(
            t.shape == (1, n, h, 128)
            and t.stride()[1:] == (8192, 128, 1)
            and t.dtype == torch.bfloat16
            and t.device == device
            and t.data_ptr() % 8 == 0
            and not t.is_neg()
            for t, h in ((q, 16), (k, 16), (v, 32))
        )
        and tensor(beta, device, torch.bfloat16, (1, n, 32))
        and tensor(g, device, torch.float32, (1, n, 32))
    )


def _launch(fn, q, k, v, beta, mq, mk, pair):
    n = q.size(1)
    dims = mq.shape[:3]
    qout, kout = (mq.new_empty((*dims, 64, 128)) for _ in range(2))
    keys, values = (mq.new_empty((*dims, 128, 64)) for _ in range(2))
    intra = torch.empty_like(pair)
    membership._launch(
        fn,
        32 * dims[2],
        256,
        q,
        k,
        v,
        beta,
        qout,
        kout,
        keys,
        values,
        mq,
        mk,
        pair,
        intra,
        rows=dims[0],
        control=n,
    )
    return qout, kout, keys.transpose(-1, -2), values.transpose(-1, -2), intra


def _compute(fn, q, k, v, beta, cum):
    from . import prefill

    pair, mq, mk = prefill._multipliers(cum)
    return _launch(fn, q, k, v, beta, mq, mk, pair)


def _inline_launch(fn, q, k, v, beta, cum):
    """One cumulative row per CTA, with no global pair or multiplier grids."""
    n = q.size(1)
    dims = (1, 32, (n + 63) // 64)
    if not tensor(cum, q.device, torch.float32, (*dims, 64)):
        raise ValueError("Expected contiguous cumulative FP32 decays")
    qout, kout = (cum.new_empty((*dims, 64, 128)) for _ in range(2))
    keys, values = (cum.new_empty((*dims, 128, 64)) for _ in range(2))
    intra = cum.new_empty((*dims, 64, 64))
    membership._launch(
        fn,
        32 * dims[2],
        256,
        q,
        k,
        v,
        beta,
        qout,
        kout,
        keys,
        values,
        cum,
        intra,
        control=n,
    )
    return qout, kout, keys.transpose(-1, -2), values.transpose(-1, -2), intra


def prepare(q, k, v, g, beta, cum):
    calls = _plan.get()
    inline = _inline.get()
    name = _PANELS if _panels.get() else _INLINE if inline else _NAME
    if calls is None or prompt._observation.get() is not None:
        return None
    if not (
        supported(q)
        and _raw(q, k, v, g, beta)
        # Qualification and module loading must already have succeeded in
        # eager warmup. Both helpers refuse a cold lookup during capture.
        and _recordable(q)
        and not torch.are_deterministic_algorithms_enabled()
        and torch.get_float32_matmul_precision() == "highest"
        and os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") != "1"
        and triangle._version()
        and qualified(name, q.device)
    ):
        return None
    functions = membership._loaded(q.device)
    if functions is None:
        return None
    from . import prefill

    if cum is None:
        cum = prefill._cumulative(g)
    elif not tensor(cum, q.device, torch.float32, (1, 32, (q.size(1) + 63) // 64, 64)):
        return None
    apply = _inline_launch if inline else _compute
    result = apply(functions[name], q, k, v, beta, cum)
    calls[name] += 1
    record = _record.get()
    if record is not None and torch.cuda.is_current_stream_capturing():
        record[2][name] += 1
    return (*result, cum)


def check(device, generator, *, inline_decay=False, panels=False):
    """Compare each output against the existing fallback on this device."""
    from . import prefill

    fns = membership._loaded(device)
    if fns is None:
        return False
    n = 257
    packed = torch.randn(
        1, n, 8192, device=device, dtype=torch.bfloat16, generator=generator
    )
    packed[:, ::5, :2048].fill_(-0.0)
    packed[:, 1::5, 2048:4096].mul_(2.0**-61)
    q, k, v = (t.view(1, n, -1, 128) for t in packed.split((2048, 2048, 4096), -1))
    beta = torch.rand(1, n, 32, device=device, dtype=packed.dtype, generator=generator)
    g = (
        -torch.rand(1, n, 32, device=device, generator=generator, dtype=torch.float32)
        * 0.05
    )
    if inline_decay or panels:
        # Exercise subnormal decay products, exact zero and underflow.
        g[:, :, ::3] *= 80.0
        g[:, :, 1::3] *= 400.0
        g[:, ::7, 2::3] = -0.0
    # Never recurse into the qualification lock. This switch also bypasses
    # the two separate Rust kernels, leaving native BMM and both solves.
    with prompt.observe(equations=False), fused_delta_prepare(False):
        ref = prefill._prepare(q, k, v, g, beta, None)
    apply = _inline_launch if (inline_decay or panels) else _compute
    name = _PANELS if panels else _INLINE if inline_decay else _NAME
    got = apply(fns[name], q, k, v, beta, prefill._cumulative(g))
    return all(
        x.stride() == y.stride()
        and torch.equal(x.view(torch.int32), y.view(torch.int32))
        for x, y in zip(got, ref[:5], strict=True)
    )
