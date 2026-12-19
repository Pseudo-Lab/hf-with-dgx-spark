"""Transpose the packed codes of dense matrices for 16-lane GB10 GEMV.

Each lane accumulates one k mod 16 sum. A 32-bit load supplies a lane
with eight consecutive steps. Adjacent rows share a 16-row slab. Within
each slab, 128-channel blocks are adjacent in the order the warps read them.
Store each affine parameter or byte half across the 16 rows before advancing.
The same code, tag and column scale can feed multiple ordered positions. The full matrix for prefill is decoded in
normal row order, without holding a second copy of its compressed codes.
"""

import torch
import triton
import triton.language as tl

from . import paired_rows
from .kernels import _halves


@triton.jit
def _permute(W, T):
    block = tl.program_id(0) * 8 + tl.arange(0, 8)
    lane = tl.arange(0, 16)
    c = block[:, None] * 16 + lane[None, :] // 8
    shift = (lane[None, :] % 8) * 4
    packed = tl.full((8, 16), 0, tl.int32)
    for i in tl.static_range(8):
        word = tl.load(W + c + i * 2)
        packed = packed | (((word >> shift) & 15) << (4 * i))
    tl.store(T + block[:, None] * 16 + lane[None, :], packed)


def _words(t):
    out = torch.empty_like(t)
    _permute[(t.numel() // 128,)](t, out, num_warps=4)
    return out


def _bytes(t):
    return t.reshape(-1, 2, 4, 16).transpose(2, 3).contiguous().view_as(t)


def transform(w):
    if getattr(w, "lane_words", False):
        return
    n, m, k = w.shape
    if getattr(w, "fragment_words", False) or m % 16 or k % 256:
        raise ValueError("Requires groups of 16 rows and 256 columns")

    def order(t):
        return (
            t.view(n * m // 16, 16, k // 128, -1)
            .transpose(1, 2)
            .contiguous()
            .view_as(t)
        )

    def meta(t):
        return t.view(-1, 16, k // 128, 4).permute(0, 2, 3, 1).contiguous().view_as(t)

    if w.bits == 4 and w.group == 32 and w.scale.dtype == torch.float16:
        w.low, w.scale, w.bias = order(_words(w.low)), meta(w.scale), meta(w.bias)
    elif w.bits == 8:
        from . import symmetric

        symmetric.transform(w, fragments=False)
    elif w.bits == 12:
        lo, hi, side = _bytes(w.low), _words(w.high), _bytes(w.literals)
        low = (
            lo.view(-1, 16, k // 128, 2, 64)
            .permute(0, 2, 3, 1, 4)
            .contiguous()
            .view_as(lo)
        )
        w.low, w.high, w.literals, w.tags = low, order(hi), side, order(w.tags)
    else:
        raise ValueError("Expected a W4g32, W8g128 or lossless projection")
    w.lane_words = True


@triton.jit
def _restore(
    W,
    Lo,
    Tags,
    Side,
    Scale,
    Bias,
    Column,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    row = i // K
    block = (row // 16) * (K // 128 * 16) + i % K // 128 * 16 + row % 16
    col = i % 16
    step = i // 16 % 8
    d = (tl.load(W + block * 16 + col) >> (4 * step)) & 15
    if B == 4:
        s = tl.load(Scale + (block // 16 * 4 + step // 2) * 16 + block % 16).to(
            tl.float32
        )
        b = tl.load(Bias + (block // 16 * 4 + step // 2) * 16 + block % 16).to(
            tl.float32
        )
        c = tl.load(Column + (i // (M * K)) * K + i % K).to(tl.float32)
        w = (s * d.to(tl.float32) + b) * c
    else:
        tag = tl.load(Tags + block)
        off = (step // 4) * 64 + col * 4 + step % 4
        low = tl.load(
            Lo
            + (block // 16 * 2 + step // 4) * 16 * 64
            + block % 16 * 64
            + col * 4
            + step % 4
        ).to(tl.int32)
        raw = tl.load(Side + (-1 - tag) * 128 + off, mask=tag < 0, other=0)
        hi = tl.where(tag < 0, raw, (tag + (d & 7)) | ((d & 8) << 4))
        w = ((hi << 8) | low).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    tl.store(Out + i, w)


def restore(w):
    if w.bits == 8:
        from . import symmetric

        return symmetric.restore(w)
    n, m, k = w.shape
    y = torch.empty((n, m, k), device=w.low.device, dtype=torch.bfloat16)
    if w.bits == 4:
        ptrs = w.low, None, None, None, w.scale, w.bias, w.column
    else:
        ptrs = w.high, w.low, w.tags, w.literals, None, None, None
    _restore[(y.numel() // 512,)](*ptrs, y, m, k, w.bits, num_warps=4)
    return y


@triton.jit
def _final(v, R: tl.constexpr):
    v8 = _halves(v, R, 8)
    v4 = _halves(v8, R, 4)
    v2 = _halves(v4, R, 2)
    return tl.reshape(_halves(v2, R, 1), (R,))


@triton.jit
def _project(
    X,
    W,
    H,
    S,
    A,
    C,
    Y,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    U: tl.constexpr,
    B: tl.constexpr,
    D: tl.constexpr,
):
    tile = tl.program_id(1)
    row = tile * M + tl.program_id(0) * R + tl.arange(0, R)
    lane = tl.arange(0, 16)
    # Static tuples keep each lane accumulator live across tiles.
    sums = ()
    for a in tl.static_range(D):
        sums += (tl.full((R, 16), 0.0, tl.float32),)
    for t in range(K // (U * 128)):
        for u in tl.static_range(U):
            step = t * U + u
            block = (row // 16) * (K // 128 * 16) + step * 16 + row % 16
            if B == 4:
                word = tl.load(W + block[:, None] * 16 + lane[None, :])
                for j in tl.static_range(4):
                    s = tl.load(S + (block // 16 * 4 + j) * 16 + block % 16).to(
                        tl.float32
                    )
                    b = tl.load(A + (block // 16 * 4 + j) * 16 + block % 16).to(
                        tl.float32
                    )
                    for k in tl.static_range(2):
                        loc = step * 128 + j * 32 + k * 16 + lane
                        f = tl.load(C + tile * K + loc).to(tl.float32)
                        code = (word >> (j * 8 + k * 4)) & 15
                        raw = (code.to(tl.float32) * s[:, None] + b[:, None]) * f[
                            None, :
                        ]
                        w = raw.to(tl.bfloat16).to(tl.float32)
                        result = ()
                        for a in tl.static_range(D):
                            x = tl.load(X + loc + a * K).to(tl.float32)
                            result += (sums[a] + w * x[None, :],)
                        sums = result
            elif B == 8:
                s = tl.load(S + block).to(tl.float32)
                for j in tl.static_range(2):
                    word = tl.load(
                        W
                        + (block[:, None] // 16 * 2 + j) * 256
                        + block[:, None] % 16 * 16
                        + lane[None, :]
                    )
                    for k in tl.static_range(4):
                        loc = step * 128 + (4 * j + k) * 16 + lane
                        code = (word >> (k * 8)).to(tl.int8).to(tl.float32)
                        w = (code * s[:, None]).to(tl.bfloat16).to(tl.float32)
                        result = ()
                        for a in tl.static_range(D):
                            x = tl.load(X + loc + a * K).to(tl.float32)
                            result += (sums[a] + w * x[None, :],)
                        sums = result
            else:
                tag = tl.load(S + block)
                nib = tl.load(H + block[:, None] * 16 + lane[None, :])
                for j in tl.static_range(2):
                    low = tl.load(
                        W
                        + (block[:, None] // 16 * 2 + j) * 16 * 16
                        + block[:, None] % 16 * 16
                        + lane[None, :]
                    )
                    lit = tl.load(
                        A + (-1 - tag[:, None]) * 32 + j * 16 + lane[None, :],
                        mask=tag[:, None] < 0,
                        other=0,
                    )
                    h = nib >> (16 * j)
                    h = ((h & 0xFF00) << 8) | (h & 0xFF)
                    h = (h & 0x000F000F) | ((h & 0x00F000F0) << 4)
                    base = tag[:, None] * 0x01010101
                    high = tl.where(
                        tag[:, None] < 0,
                        lit,
                        (base + (h & 0x07070707)) | ((h & 0x08080808) << 4),
                    )
                    for k in tl.static_range(4):
                        loc = step * 128 + (4 * j + k) * 16 + lane
                        hi = high >> (8 * k)
                        bits = (((low >> (8 * k)) & 255) | (hi << 8)).to(tl.uint16)
                        w = bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
                        result = ()
                        for a in tl.static_range(D):
                            x = tl.load(X + loc + a * K).to(tl.float32)
                            result += (sums[a] + w * x[None, :],)
                        sums = result
    for a in tl.static_range(D):
        tl.store(Y + row + a * M * tl.num_programs(1), _final(sums[a], R))


def _layout(d, n, bits):
    # Rows, columns unrolled per iteration (128 each), software stages.
    if bits == 4:
        if n == 97:
            return {1: (2, 1, 1), 2: (2, 2, 1), 3: (4, 1, 2), 4: (4, 2, 3)}.get(
                d, (4, 1, 1)
            )
        return (4, 2, 2) if d == 1 else (4, 1, 1)
    if n == 97:
        return {1: (4, 2, 2), 2: (2, 2, 3), 3: (2, 1, 2), 4: (4, 1, 1)}.get(
            d, (2, 1, 1)
        )
    return (2, 2, 2) if d == 1 else (2, 2, 1)


def gemv(x, w):
    n, m, k = w.shape
    d = x.numel() // k
    if not (
        1 <= d <= 8
        and x.shape[-1] == k
        and x.is_contiguous()
        and not x.is_neg()
        and getattr(w, "lane_words", False)
    ):
        raise ValueError("Expected one to eight GB10 projection rows")
    y = torch.empty((*x.shape[:-1], m * n), device=x.device, dtype=x.dtype)
    if w.bits == 8 and m == 2048 and k in (2048, 4096):
        paired_rows._product[(m // 4, n)](
            x, w.low.view(torch.int32), w.scale, y, m, k, d, num_warps=1, num_stages=2
        )
        return y
    return _baseline(x, w, y)


def _baseline(x, w, y):
    n, m, k = w.shape
    d = x.numel() // k
    r, u, stages = _layout(d, n, w.bits)
    if w.bits == 8:
        ptrs = (w.low.view(torch.int32), None, w.scale, None, None)
    elif w.bits == 4:
        ptrs = (w.low, None, w.scale, w.bias, w.column)
    else:
        ptrs = (
            w.low.view(torch.int32),
            w.high,
            w.tags,
            w.literals.view(torch.int32),
            None,
        )
    _project[(m // r, n)](
        x, *ptrs, y, m, k, r, u, w.bits, d, num_warps=1, num_stages=stages
    )
    return y
