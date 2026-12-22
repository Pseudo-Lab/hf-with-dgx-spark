from .sdpa import _mma

"""Graph-capturable path for multiple lengths and shared physical K/V.

Each query sees one more live token. A graph launches one upper bound on
the grid and the device computes all true strides from its starting position.
"""

import torch
import triton
import triton.language as tl

from .sdpa import _combine, _parts_core, _peak, _pv_tile, _reduce, _scan


@triton.jit
def _maxima(L, Tile, Position, capacity: tl.constexpr):
    j = tl.program_id(1)
    t = (tl.load(Position).to(tl.int32) + j) // 128 + 1
    if tl.program_id(0) < t * 16:
        _peak(L + j * 16 * capacity, Tile + j * (capacity // 8))


@triton.jit
def _prefix(Tile, M, Position, capacity: tl.constexpr):
    j = tl.program_id(1)
    t = (tl.load(Position).to(tl.int32) + j) // 128 + 1
    off = j * (capacity // 8)
    _scan(Tile + off, M + off, t, capacity // 128)


@triton.jit
def _partials(L, M, P, B, S, Position, capacity: tl.constexpr):
    j = tl.program_id(1)
    t = (tl.load(Position).to(tl.int32) + j) // 128 + 1
    if tl.program_id(0) < t * 16:
        data = j * 16 * capacity
        off = j * (capacity // 8)
        _parts_core(L + data, M + off, P + data, B + off, S + off * 4, t, 16)


@triton.jit
def _denominator(S, B, A, Position, capacity: tl.constexpr):
    j = tl.program_id(1)
    t = (tl.load(Position).to(tl.int32) + j) // 128 + 1
    off = j * (capacity // 8)
    _reduce(S + off * 4, B + off, A + j * 16, t)


@triton.jit
def _product(P, V, U, Position, capacity: tl.constexpr):
    # Interleave queries to reuse the same V fragment across the block.
    group = tl.program_id(2)
    rows: tl.constexpr = capacity // 128
    d = tl.num_programs(2) // rows
    j = group % d
    i = group // d
    n = tl.load(Position).to(tl.int32) + j + 1
    if i * 128 < n:
        _pv_tile(
            P + j * 16 * capacity,
            V,
            U + j * rows * 4096,
            n,
            (n + 127) // 128,
            i,
            capacity,
        )


@triton.jit
def _ordered(U, A, B, Y, Position, capacity: tl.constexpr):
    j = tl.program_id(2)
    t = (tl.load(Position).to(tl.int32) + j) // 128 + 1
    alpha = A + j * 16
    out = Y + j * 4096
    partial = U + j * (capacity // 128) * 4096
    if t == 1:
        h = tl.program_id(1)
        r = h * 256 + tl.program_id(0) * 32 + tl.arange(0, 32)
        tl.store(out + r, tl.load(partial + r) * tl.load(alpha + h))
    else:
        _combine(partial, alpha, B + j * (capacity // 8), out, t, 32)


def distribution(logits, prob, alpha, scale, position, capacity, opt):
    d = logits.size(0)
    scratch = torch.empty_like(scale)
    peaks = torch.empty_like(scale)
    sums = scale.new_empty((d, capacity // 128, 16, 4))
    _maxima[(capacity // 8, d)](logits, scratch, position, capacity, **opt)
    _prefix[(16, d)](
        scratch, peaks, position, capacity, num_warps=4, enable_fp_fusion=False
    )
    _partials[(capacity // 8, d)](
        logits, peaks, prob, scale, sums, position, capacity, **opt
    )
    _denominator[(1, d)](sums, scale, alpha, position, capacity, **opt)


def values(prob, v, alpha, scale, y, position, capacity, opt):
    count = y.size(0)
    partial = alpha.new_empty((count, capacity // 128, 16, 256))
    _product[(8, 2, count * (capacity // 128))](
        prob, v, partial, position, capacity, **opt
    )
    _ordered[(8, 16, count)](partial, alpha, scale, y, position, capacity, **opt)


@triton.jit
def _pruned(Read, P, V, U, n, T, i, stride):
    P = P.to(tl.pointer_type(tl.int32))
    g = tl.program_id(1)
    lane = tl.arange(0, 32)
    h = g * 8 + lane // 4
    p = lane % 4
    d = tl.program_id(0) * 32 + (lane // 4) * 4
    row = g * 8 + p * 2
    z = tl.full((32,), 0.0, tl.float32)
    # Read two pairs of V columns with each load. The two independent
    # accumulators retain the original 16 K=8 instructions per tile.
    V = V.to(tl.pointer_type(tl.uint32))
    r0, s0, t0, u0 = z, z, z, z
    r1, s1, t1, u1 = z, z, z, z
    col = tl.arange(0, 2)
    for j in tl.static_range(16):
        k = i * 128 + j * 8 + p * 2
        vv = V + (g * stride + k) * 128 + d // 2
        active = tl.load(Read + k)
        later = tl.load(Read + k + 1)
        x = tl.load(vv[:, None] + col[None, :], mask=active[:, None], other=0)
        y = tl.load(vv[:, None] + col[None, :] + 128, mask=later[:, None], other=0)
        a = (x & 65535) | (y << 16)
        b = (x >> 16) | (y & 0xFFFF0000)
        v = tl.load(P + h * T * 64 + i * 64 + j * 4 + p)
        a_0, a_1 = tl.split(a)
        b_0, b_1 = tl.split(b)
        r0, s0, t0, u0 = _mma(a_0, b_0, v, r0, s0, t0, u0)
        r1, s1, t1, u1 = _mma(a_1, b_1, v, r1, s1, t1, u1)
    addr = U + (i * tl.num_programs(1) * 8 + row) * 256 + d
    tl.store(addr + 0, r0)
    tl.store(addr + 256, s0)
    tl.store(addr + 1, t0)
    tl.store(addr + 257, u0)
    tl.store(addr + 2, r1)
    tl.store(addr + 258, s1)
    tl.store(addr + 3, t1)
    tl.store(addr + 259, u1)


@triton.jit
def _skip(P, V, U, Position, Read, capacity: tl.constexpr):
    # Interleave queries to reuse the same V fragment across the block.
    group = tl.program_id(2)
    rows: tl.constexpr = capacity // 128
    d = tl.num_programs(2) // rows
    j = group % d
    i = group // d
    n = tl.load(Position).to(tl.int32) + j + 1
    if i * 128 < n:
        _pruned(
            Read + j * capacity,
            P + j * 16 * capacity,
            V,
            U + j * rows * 4096,
            n,
            (n + 127) // 128,
            i,
            capacity,
        )
