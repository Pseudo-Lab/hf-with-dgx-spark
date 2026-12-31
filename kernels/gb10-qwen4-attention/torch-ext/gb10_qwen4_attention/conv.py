"""Qwen4 4-tap causal depthwise convolution and BF16 SiLU."""

import torch
import triton
import triton.language as tl

from .runtime import BATCHES, supported, tensor
from .tables import lookup


@triton.jit
def _silu(table, x):
    index = x.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
    return tl.load(table + index)


@triton.jit(do_not_specialize=["time_stride", "channel_stride", "row_stride"])
def _causal(X, W, Table, Y, time_stride, channel_stride, row_stride):
    start = tl.program_id(1) * row_stride
    X += start
    Y += start
    pid = tl.program_id(0)
    t = pid // 32
    col = pid % 32 * 256 + tl.arange(0, 256)
    acc = tl.full((256,), 0.0, tl.float32)
    for j in tl.static_range(4):
        src = t - 3 + j
        x = tl.load(
            X + src * time_stride + col * channel_stride, mask=src >= 0, other=0.0
        ).to(tl.float32)
        w = tl.load(W + col * 4 + j).to(tl.float32)
        # ATen conv_depthwise2d_forward_kernel_generic skips out-of-range
        # taps and uses FP32 FMA in increasing kernel order.
        acc = tl.where(src >= 0, tl.fma(x, w, acc), acc)
    tl.store(Y + t * 8192 + col, _silu(Table, acc))


@triton.jit
def _decode(X, State, W, Table, Y):
    col = tl.program_id(0) * 256 + tl.arange(0, 256)
    a = tl.load(State + 4 * col + 1)
    b = tl.load(State + 4 * col + 2)
    c = tl.load(State + 4 * col + 3)
    d = tl.load(X + col)
    tl.store(State + 4 * col, a)
    tl.store(State + 4 * col + 1, b)
    tl.store(State + 4 * col + 2, c)
    tl.store(State + 4 * col + 3, d)
    w = W + 4 * (col % 8192)
    acc = tl.full((256,), 0.0, tl.float32)
    acc = tl.fma(a.to(tl.float32), tl.load(w).to(tl.float32), acc)
    acc = tl.fma(b.to(tl.float32), tl.load(w + 1).to(tl.float32), acc)
    acc = tl.fma(c.to(tl.float32), tl.load(w + 2).to(tl.float32), acc)
    acc = tl.fma(d.to(tl.float32), tl.load(w + 3).to(tl.float32), acc)
    tl.store(Y + col, _silu(Table, acc))


def _run(x, weight, table):
    # Produce channel-last storage for the following Q/K/V split.
    n = x.size(-1)
    y = torch.empty((x.size(0), n, 8192), dtype=x.dtype, device=x.device)
    _causal[(32 * n, x.size(0))](
        x,
        weight,
        table,
        y,
        x.stride(-1),
        x.stride(-2),
        8192 * n,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y.transpose(1, 2)


def _update(x, state, weight, table):
    y = torch.empty_like(x)
    _decode[(32 * x.size(0),)](
        x, state, weight, table, y, num_warps=4, enable_fp_fusion=False
    )
    return y


def causal(
    original, hidden_states, weight, bias=None, activation=None, dilation=1, **kwargs
):
    x = hidden_states
    if (
        activation == "silu"
        and bias is None
        and dilation == 1
        and supported(x)
        and kwargs.get("seq_idx") is None
        and kwargs.get("cu_seqlens") is None
        and x.ndim == 3
        and x.size(0) in BATCHES
        and x.size(1) == 8192
        and 0 < x.size(-1) <= (32768 if x.size(0) == 1 else 8192) // x.size(0) + 4
        and x.dtype == torch.bfloat16
        and not x.is_neg()
        and (x.is_contiguous() or x.transpose(1, 2).is_contiguous())
        and tensor(weight, x.device, x.dtype, (8192, 4))
    ):
        tables = lookup(x.device)
        if tables is not None:
            return _run(x, weight, tables[0])
    return original(x, weight, bias, activation=activation, dilation=dilation, **kwargs)


def decode(
    original, hidden_states, conv_state, weight, bias=None, activation=None, **kwargs
):
    x = hidden_states
    if (
        activation == "silu"
        and bias is None
        and supported(x)
        and not kwargs
        and x.ndim == 3
        and x.size(0) in BATCHES
        and tensor(x, x.device, torch.bfloat16, (x.size(0), 8192, 1))
        and tensor(weight, x.device, x.dtype, (8192, 4))
        and tensor(conv_state, x.device, x.dtype, (x.size(0), 8192, 4))
        and conv_state.untyped_storage().data_ptr()
        not in (x.untyped_storage().data_ptr(), weight.untyped_storage().data_ptr())
    ):
        tables = lookup(x.device)
        if tables is not None:
            return _update(x, conv_state, weight, tables[0])
    return original(x, conv_state, weight, bias, activation=activation, **kwargs)
