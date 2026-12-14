"""Single-token projections for Qwen4's four-stream residual mixer.

The 8192 -> 256 reduction is split into 43 *rounded* partials on this
cuBLAS backend. A single FP32 accumulator can produce different BF16 bits.
"""

import torch
import triton
import triton.language as tl

from .kernels import _args, _matrix


@triton.jit
def _partial(
    X,
    Low,
    High,
    Scale,
    Bias,
    Column,
    Partials,
    R: tl.constexpr,
    B: tl.constexpr,
    G: tl.constexpr,
):
    part = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    acc = tl.full((R, 16), 0.0, tl.float32)
    # 42 x 192 + 128. Preserve each K16 MMA and the BF16 writeback.
    for t in tl.static_range(3):
        tile = part * 3 + t
        valid = tile < 128
        w = _matrix(
            Low, High, Scale, Bias, Column, 0, row, tile, valid, 256, 8192, B, G, R, 64
        )
        x = tl.load(X + tile * 64 + tl.arange(0, 64), mask=valid, other=0.0)
        acc = tl.dot(w, tl.broadcast_to(x[:, None], (64, 16)), acc)
    lane = tl.arange(0, 16)
    tl.store(
        Partials + part * 256 + row[:, None] + lane[None, :],
        acc,
        mask=lane[None, :] == 0,
    )


@triton.jit
def _finish(Partials, Y):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    # Strict serial FP32 fold, even when it would be cheaper to pair sums.
    y = tl.load(Partials + row).to(tl.float32)
    for p in tl.static_range(1, 43):
        y += tl.load(Partials + p * 256 + row).to(tl.float32)
    tl.store(Y + row, y)


@triton.jit
def _up(
    X,
    Low,
    High,
    Scale,
    Bias,
    Column,
    Y,
    R: tl.constexpr,
    B: tl.constexpr,
    G: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    acc = tl.full((R, 16), 0.0, tl.float32)
    for t in tl.static_range(2):
        w = _matrix(
            Low, High, Scale, Bias, Column, 0, row, t, True, 8192, 256, B, G, R, 128
        )
        x = tl.load(X + t * 128 + tl.arange(0, 128))
        acc = tl.dot(w, tl.broadcast_to(x[:, None], (128, 16)), acc)
    lane = tl.arange(0, 16)
    tl.store(Y + row[:, None] + lane[None, :], acc, mask=lane[None, :] == 0)


def project(x, w):
    _, m, k = w.shape
    y = torch.empty((*x.shape[:-1], m), device=x.device, dtype=x.dtype)
    args = _args(w)
    if (m, k) == (8192, 256):
        rows, warps = (16, 1) if w.bits == 12 else (64, 4)
        _up[(8192 // rows,)](
            x, *args, y, rows, w.bits, w.group, num_warps=warps, num_stages=1
        )
    elif (m, k) == (256, 8192):
        p = torch.empty((43, 256), device=x.device, dtype=x.dtype)
        rows, warps = (16, 1) if w.bits == 12 else (32, 2)
        _partial[(256 // rows, 43)](
            x, *args, p, rows, w.bits, w.group, num_warps=warps, num_stages=1
        )
        _finish[(8,)](p, y, num_warps=1)
    else:
        raise ValueError("Unexpected HC projection")
    return y
