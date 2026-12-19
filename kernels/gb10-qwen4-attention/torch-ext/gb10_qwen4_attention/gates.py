"""Output gate and Qwen4's four-way residual mixer."""

import torch
import triton
import triton.language as tl

from .runtime import BATCHES, supported, tensor
from .tables import lookup


@triton.jit
def _sigmoid_product(X, Gate, Table, off):
    value = tl.load(X + off).to(tl.float32)
    bits = tl.load(Gate + off).to(tl.uint16, bitcast=True)
    sig = tl.load(Table + bits.to(tl.int32)).to(tl.float32)
    return (value * sig).to(tl.bfloat16)


@triton.jit
def _mix(X, Gate, Inject, Sigmoid, Factors, Y, Out, COMBINE: tl.constexpr):
    pid = tl.program_id(0)
    t = pid // 8
    col = (pid % 8) * 256 + tl.arange(0, 256)
    accum = tl.full((256,), 0.0, tl.float32)
    for i in tl.static_range(4):
        val = _sigmoid_product(X, Gate, Sigmoid, t * 8192 + i * 2048 + col)
        accum = accum + val.to(tl.float32)
    tl.store(Y + t * 2048 + col, tl.where(accum == 0.0, 0.0, accum) * 0.25)
    if COMBINE:  # noqa: SIM102 - discard the optional pointer at compile time
        if pid % 8 == 0:
            dst = t * 4 + tl.arange(0, 4)
            bits = tl.load(Inject + dst).to(tl.uint16, bitcast=True)
            tl.store(Out + dst, tl.load(Factors + bits.to(tl.int32)))


@triton.jit
def _gate(X, Gate, Table, Y):
    head = tl.program_id(0)
    col = tl.arange(0, 256)
    result = _sigmoid_product(X + head * 256, Gate + head * 512, Table, col)
    tl.store(Y + head * 256 + col, result)


def _combine(x, gate, inject, tables):
    y = torch.empty((*x.shape[:2], 2048), device=x.device, dtype=x.dtype)
    weights = torch.empty_like(inject) if inject is not None else None
    _mix[(x.size(0) * x.size(1) * 8,)](
        x,
        gate,
        inject,
        tables[1],
        tables[2],
        y,
        weights,
        inject is not None,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y, weights


def residual(original, hyper_input):
    layer = original.__self__
    x = hyper_input
    if (
        layer.training
        or not supported(x)
        or x.ndim != 3
        or x.size(0) not in BATCHES
        or not 1 <= x.size(0) * x.size(1) <= (32768 if x.size(0) == 1 else 8192)
        or not tensor(x, x.device, torch.bfloat16, (*x.shape[:2], 8192))
    ):
        return original(x)
    tables = lookup(x.device)
    if tables is None:
        return original(x)
    normalized = layer.hc_norm(x)
    inner = torch.nn.functional.silu(layer.input_mix_weight_down(normalized) / 4)
    gate = layer.input_mix_weight_up(inner)
    inject = (
        None
        if layer.block_inject_weight is None
        else layer.block_inject_weight(normalized)
    )
    if (
        not tensor(normalized, x.device, x.dtype, x.shape)
        or not tensor(gate, x.device, x.dtype, x.shape)
        or (
            inject is not None
            and not tensor(inject, x.device, x.dtype, (*x.shape[:2], 4))
        )
    ):
        return original(x)
    result, weights = _combine(normalized, gate, inject, tables)
    if weights is None:
        return result
    return result, x, weights


def attention_output(x, gate):
    tables = lookup(x.device)
    if (
        tables is None
        or not x.is_contiguous()
        or not tensor(x, x.device, torch.bfloat16, gate.shape)
        or gate.device != x.device
        or gate.dtype != x.dtype
        or gate.is_neg()
        or gate.stride(-1) != 1
        or gate.stride(-2) != 512
        or gate.stride(-3) != 8192
        or (gate.size(0) > 1 and gate.stride(0) != gate.size(1) * 8192)
    ):
        return (
            x.reshape(*x.shape[:2], -1).contiguous()
            * gate.reshape(*x.shape[:2], -1).sigmoid()
        )
    y = torch.empty_like(x)
    _gate[(x.size(0) * x.size(1) * 16,)](
        x, gate, tables[1], y, num_warps=4, enable_fp_fusion=False
    )
    return y.view(*x.shape[:2], 4096)
