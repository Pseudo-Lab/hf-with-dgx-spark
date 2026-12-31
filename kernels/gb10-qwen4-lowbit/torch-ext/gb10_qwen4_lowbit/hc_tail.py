"""Couple four BF16 gates on one CTA, for independent one-token projections."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from . import front, hyper, mixer, refine, symmetric

_MODE = ContextVar("gb10_short_residual", default=None)


@contextmanager
def short_residual(mode="both"):
    """Choose a fixed norm, mixer or combined implementation before graph capture."""
    if (
        type(mode) is not str
        or mode not in ("norm", "mixer", "both")
        or _MODE.get() is not None
    ):
        raise ValueError("Choose one short residual policy per decoder")
    mark = _MODE.set(mode)
    try:
        yield
    finally:
        _MODE.reset(mark)


def _check(x):
    if not (
        x.is_cuda
        and x.ndim == 3
        and 1 <= x.size(0) <= 8
        and x.device.index == torch.cuda.current_device()
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cuda")
    ):
        raise ValueError("Use one through eight private GB10 rows")
    n = x.size(0)
    refine._tensor(x, (n, 1, 8192), torch.bfloat16, x.device, 8)
    return n


def join(binding, op, x, y, f):
    n = _check(x)
    layer = op.hc_norm
    if layer.training or layer.eps != 1e-6 or layer.group_size != 2048:
        raise ValueError("Expected frozen grouped RMSNorm")
    for t, shape in ((y, (n, 1, 2048)), (f, (n, 1, 4)), (layer.weight, (8192,))):
        refine._tensor(t, shape, x.dtype, x.device, 8)
    out, norm = torch.empty_like(x), torch.empty_like(x)
    _, functions, launch = binding
    launch(functions["residual_decode"], n * 4, 128, x, y, f, layer.weight, out, norm)
    front._hit("short_residual_norm")
    return out, norm


def _prepare(binding, x, parts, inject, table):
    n = _check(x)
    refine._tensor(inject, (4, 8192), x.dtype, x.device, 2)
    refine._tensor(parts, (n, 43, 256), x.dtype, x.device, 2)
    refine._tensor(table, (65536,), x.dtype, x.device, 2)
    inner = x.new_empty((n, 1, 256))
    raw = x.new_empty((n, 116), dtype=torch.float32)
    _, functions, launch = binding
    launch(
        functions["hc_tail_prepare"],
        124,
        32,
        parts,
        table,
        x,
        inject,
        inner,
        raw,
        rows=n,
    )
    front._hit("hc_tail_prepare")
    return inner, raw


def _up(binding, x, inner, raw, up, tables):
    # Call only on the decoder's immutable packed matrices. mixer.ready
    # checks literal ranges and scale values once, before capture.
    n = _check(x)
    refine._tensor(inner, (n, 1, 256), x.dtype, x.device, 4)
    refine._tensor(raw, (n, 116), torch.float32, x.device, 4)
    for table in (tables[1], tables[2]):
        refine._tensor(table, (65536,), x.dtype, x.device, 2)
    if not mixer._layout(up, mixer._UP, x.device):
        raise ValueError("Expected a packed 8192 x 256 residual up projection")
    if type(up) is symmetric.Symmetric:
        name = "hc_tail_i8"
        planes = (up.low, up.scale)
    else:
        name = "hc_tail_exact"
        planes = (up.low, up.high, up.tags, up.literals)
    y = x.new_empty((n, 1, 2048))
    weights = x.new_empty((n, 1, 4))
    _, functions, launch = binding
    launch(
        functions[name],
        128 + n,
        128,
        inner,
        *planes,
        x,
        tables[1],
        raw,
        tables[2],
        y,
        weights,
        control=n,
    )
    front._hit(name)
    return y, weights


def project(binding, op, x, tables):
    """Leave the final mixer without injection on the existing path."""
    _check(x)
    down = op.input_mix_weight_down.packed
    up = op.input_mix_weight_up.packed
    if (
        type(up) is not type(down)
        or not mixer._layout(down, mixer._DOWN, x.device)
        or op.block_inject_weight is None
    ):
        raise ValueError("Expected a matching short mixer with injection")
    parts = (
        mixer._project(binding, x, down)
        if type(down) is symmetric.Symmetric
        else hyper.block(x, down, partials=True)
    )
    inner, raw = _prepare(binding, x, parts, op.block_inject_weight.weight, tables[0])
    return _up(binding, x, inner, raw, up, tables)
