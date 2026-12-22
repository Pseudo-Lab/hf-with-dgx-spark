"""Explicit CUDA addition trees for PyTorch 2.14.1 on NVIDIA GB10."""

import triton
import triton.language as tl


@triton.jit
def _split(x, N: tl.constexpr, C: tl.constexpr):
    return tl.split(tl.permute(tl.reshape(x, (2, N // 2, C)), (1, 2, 0)))


@triton.jit
def _contiguous_squares(ptr, WIDTH: tl.constexpr, LANES: tl.constexpr):
    # ATen vectorizes four adjacent elements per lane and accumulates
    # consecutive vectors into four separate registers before combining.
    offsets = tl.arange(0, LANES * 4)
    sums = tl.full((LANES * 4,), 0.0, tl.float32)
    for i in tl.static_range(WIDTH // (LANES * 4)):
        x = tl.load(ptr + offsets + i * LANES * 4).to(tl.float32)
        sums = sums + x * x
    even, odd = tl.split(tl.reshape(sums, (LANES, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    v = ((a + b) + c) + d
    for i in tl.static_range(tl.constexpr(LANES.bit_length()) - 1):
        lo, hi = tl.split(tl.trans(tl.reshape(v, (2, LANES >> (i + 1)))))
        v = lo + hi
    return tl.sum(v, axis=0)


@triton.jit
def _columns(x, C: tl.constexpr):
    # Reduce dim=-2 of a contiguous [*,128,128] FP32 matrix. The reference
    # uses 4 warps, 4 independent accumulators, and 8 iterations per warp.
    lo, hi = _split(x, 128, C)
    p0, p1 = _split(lo, 64, C)
    p2, p3 = _split(hi, 64, C)
    a, b = _split(p0, 32, C)
    c, d = _split(p1, 32, C)
    e, f = _split(p2, 32, C)
    g, h = _split(p3, 32, C)
    total = ((((((a + b) + c) + d) + e) + f) + g) + h
    lo, hi = _split(total, 16, C)
    a, b = _split(lo, 8, C)
    c, d = _split(hi, 8, C)
    warp = ((a + b) + c) + d
    lo, hi = _split(warp, 4, C)
    j, k = _split(lo + hi, 2, C)
    # ATen initializes each accumulator with +0. A reduction of only
    # negative zeros would otherwise return -0. Exact cancellation and all
    # other nonzero sums already have the right bit pattern.
    result = tl.reshape(j + k, (C,))
    return tl.where(result == 0.0, 0.0, result)
