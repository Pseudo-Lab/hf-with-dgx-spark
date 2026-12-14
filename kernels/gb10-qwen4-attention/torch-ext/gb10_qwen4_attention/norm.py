"""Qwen4 zero-centered RMSNorm for attention and hyper-connections."""

import torch
import triton
import triton.language as tl

from .reductions import _contiguous_squares
from .runtime import supported, tensor


@triton.jit
def _rms(
    X,
    W,
    Y,
    WIDTH: tl.constexpr,
    LANES: tl.constexpr,
    HEADS: tl.constexpr,
    PACK: tl.constexpr,
    PITCH: tl.constexpr,
    GROUPS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    ptr = X + ((row // HEADS) * PITCH + row % HEADS * PACK)
    square = _contiguous_squares(ptr, WIDTH, LANES)
    inv = tl.rsqrt(square * (1.0 / WIDTH) + 1e-6)
    x = tl.load(ptr + col).to(tl.float32)
    scale = tl.load(W + row % GROUPS * WIDTH + col).to(tl.float32) + 1.0
    tl.store(Y + row * WIDTH + col, (x * inv) * scale)


def lanes(width, rows):
    # Reduce.cuh::set_block_dimension FP32. A block of at most 512
    # threads processes 1,2,4,8 or 16 adjacent rows.
    return min(width // 4, 512 >> min(4, rows.bit_length() - 1))


def _norm(x, weight, width, heads, pack, pitch):
    rows = x.numel() // width
    n = lanes(width, rows)
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _rms[(rows,)](
        x,
        weight,
        y,
        width,
        n,
        heads,
        pack,
        pitch,
        weight.numel() // width,
        num_warps=1 if width < 2048 else 4,
        enable_fp_fusion=False,
    )
    return y


def rms(original, x):
    layer = original.__self__
    weight = layer.weight
    size = x.shape[-1]
    width = layer.group_size or size
    if (
        not layer.training
        and layer.eps == 1e-6
        and supported(x)
        and (width, size) in ((128, 128), (256, 256), (2048, 8192))
        and x.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and 0 < x.numel() < 2**29
        and not x.is_neg()
        and tensor(weight, x.device, torch.bfloat16, (size,))
    ):
        if x.is_contiguous():
            return _norm(x, weight, width, 1, width, width)
        # Slices from the interleaved query/gate and indexer QK projections.
        if (
            x.ndim == 4
            and x.shape[0] == 1
            and x.numel() < 2**28
            and (
                (x.shape[-2], width, x.stride(-2), x.stride(-3))
                in ((16, 256, 512, 8192), (4, 128, 128, 640))
            )
        ):
            return _norm(x, weight, width, x.shape[-2], x.stride(-2), x.stride(-3))
    return original(x)


@triton.jit(do_not_specialize=["tokens", "row_stride", "angle_stride"])
def _rope(
    X,
    W,
    Cos,
    Sin,
    Y,
    tokens,
    row_stride,
    angle_stride,
    WIDTH: tl.constexpr,
    LANES: tl.constexpr,
    HEADS: tl.constexpr,
    PACK: tl.constexpr,
    PITCH: tl.constexpr,
    ANGLE: tl.constexpr,
    TRANSPOSE: tl.constexpr,
):
    row = tl.program_id(0)
    batch = tl.program_id(1)
    X += batch * row_stride
    Cos += batch * angle_stride
    Sin += batch * angle_stride
    Y += batch * tokens * HEADS * WIDTH
    t = row // HEADS
    h = row % HEADS
    ptr = X + t * PITCH + h * PACK
    col = tl.arange(0, WIDTH)
    square = _contiguous_squares(ptr, WIDTH, LANES)
    inv = tl.rsqrt(square * (1.0 / WIDTH) + 1e-6)
    x = tl.load(ptr + col).to(tl.float32)
    scale = tl.load(W + col).to(tl.float32) + 1.0
    norm = ((x * inv) * scale).to(tl.bfloat16).to(tl.float32)
    # Partial RoPE rotates only the first 64 channels. Each BF16 product
    # rounds before the final addition in Qwen4's eager implementation.
    c = tl.load(Cos + t * ANGLE + col, mask=col < 64, other=0.0).to(tl.float32)
    s = tl.load(Sin + t * ANGLE + col, mask=col < 64, other=0.0).to(tl.float32)
    other = tl.gather(norm, col ^ 32, axis=0)
    rotated = tl.where(col < 32, -other, other)
    u = (norm * c).to(tl.bfloat16).to(tl.float32)
    v = (rotated * s).to(tl.bfloat16).to(tl.float32)
    result = tl.where(col < 64, u + v, norm)
    if TRANSPOSE:
        row = h * tokens + t
    tl.store(Y + row * WIDTH + col, result)


def _rotary(x, weight, cos, sin, transpose, *, serial=False):
    batch, tokens, heads, width = x.shape
    n = lanes(width, heads if serial else batch * tokens * heads)
    y = torch.empty(
        (batch, heads, tokens, width) if transpose else x.shape,
        dtype=x.dtype,
        device=x.device,
    )
    _rope[(tokens * heads, batch)](
        x,
        weight,
        cos,
        sin,
        y,
        tokens,
        x.stride(0) if batch > 1 else 0,
        cos.stride(0) if cos.size(0) > 1 else 0,
        width,
        n,
        heads,
        x.stride(2),
        x.stride(1),
        cos.stride(1),
        transpose,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return y
