"""Transpose the packed codes of dense matrices for 16-lane GB10 GEMV.

Each lane accumulates one k mod 16 sum. A 32-bit load supplies a lane
with eight consecutive steps. The full matrix for prefill is decoded in
normal row order, without holding a second copy of its compressed codes.
"""

import torch
import triton
import triton.language as tl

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
    if w.bits == 4 and w.group == 32 and w.scale.dtype == torch.float16:
        w.low = _words(w.low)
    elif w.bits == 12:
        lo, hi, side = _bytes(w.low), _words(w.high), _bytes(w.literals)
        w.low, w.high, w.literals = lo, hi, side
    else:
        raise ValueError("Expected a W4g32 or lossless projection")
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
    block = i // 128
    col = i % 16
    step = i // 16 % 8
    d = (tl.load(W + block * 16 + col) >> (4 * step)) & 15
    if B == 4:
        s = tl.load(Scale + i // 32).to(tl.float32)
        b = tl.load(Bias + i // 32).to(tl.float32)
        c = tl.load(Column + (i // (M * K)) * K + i % K).to(tl.float32)
        w = (s * d.to(tl.float32) + b) * c
    else:
        tag = tl.load(Tags + block)
        off = (step // 4) * 64 + col * 4 + step % 4
        low = tl.load(Lo + block * 128 + off).to(tl.int32)
        raw = tl.load(Side + (-1 - tag) * 128 + off, mask=tag < 0, other=0)
        hi = tl.where(tag < 0, raw, (tag + (d & 7)) | ((d & 8) << 4))
        w = ((hi << 8) | low).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    tl.store(Out + i, w)


def restore(w):
    n, m, k = w.shape
    y = torch.empty((n, m, k), device=w.low.device, dtype=torch.bfloat16)
    if w.bits == 4:
        ptrs = w.low, None, None, None, w.scale, w.bias, w.column
    else:
        ptrs = w.high, w.low, w.tags, w.literals, None, None, None
    _restore[(y.numel() // 512,)](*ptrs, y, m, k, w.bits, num_warps=4)
    return y


@triton.jit
def _affine(
    X,
    W,
    S,
    A,
    C,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    UNROLL: tl.constexpr,
):
    i = tl.program_id(0)
    tile = tl.program_id(1)
    r = tile * M + i * R + tl.arange(0, R)
    lane = tl.arange(0, 16)
    v = tl.full((R, 16), 0.0, tl.float32)
    for t in range(K // (128 * UNROLL)):
        for u in tl.static_range(UNROLL):
            step = t * UNROLL + u
            block = r * (K // 128) + step
            word = tl.load(W + block[:, None] * 16 + lane[None, :])
            for j in tl.static_range(4):
                s = tl.load(S + block * 4 + j).to(tl.float32)
                b = tl.load(A + block * 4 + j).to(tl.float32)
                for p in tl.static_range(2):
                    loc = step * 128 + j * 32 + p * 16 + lane
                    x = tl.load(X + loc).to(tl.float32)
                    f = tl.load(C + tile * K + loc).to(tl.float32)
                    code = (word >> (j * 8 + p * 4)) & 15
                    raw = (code.to(tl.float32) * s[:, None] + b[:, None]) * f[None, :]
                    w = raw.to(tl.bfloat16)
                    v += w.to(tl.float32) * x[None, :]
    v8 = _halves(v, R, 8)
    v4 = _halves(v8, R, 4)
    v2 = _halves(v4, R, 2)
    first = tl.reshape(_halves(v2, R, 1), (R,))
    tl.store(Out + r, first)


@triton.jit
def _exact(
    X,
    W,
    H,
    S,
    L,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    UNROLL: tl.constexpr,
):
    tile = tl.program_id(1)
    row = tile * M + tl.program_id(0) * R + tl.arange(0, R)
    lane = tl.arange(0, 16)
    v = tl.full((R, 16), 0.0, tl.float32)
    for t in range(K // (UNROLL * 128)):
        for u in tl.static_range(UNROLL):
            i = t * UNROLL + u
            b = row * (K // 128) + i
            tag = tl.load(S + b)
            nib = tl.load(H + b[:, None] * 16 + lane[None, :])
            for j in tl.static_range(2):
                low = tl.load(W + b[:, None] * 32 + j * 16 + lane[None, :])
                lit = tl.load(
                    L + (-1 - tag[:, None]) * 32 + j * 16 + lane[None, :],
                    mask=tag[:, None] < 0,
                    other=0,
                )
                h = nib >> (16 * j)
                h = ((h & 0xFF00) << 8) | (h & 0xFF)
                h = (h & (0x000F000F)) | ((h & 0x00F000F0) << 4)
                base = tag[:, None] * 0x01010101
                high = tl.where(
                    tag[:, None] < 0,
                    lit,
                    (base + (h & 0x07070707)) | ((h & 0x08080808) << 4),
                )
                for k in tl.static_range(4):
                    x = tl.load(X + i * 128 + (4 * j + k) * 16 + lane).to(tl.float32)
                    hi = high >> (8 * k)
                    code = (((low >> (8 * k)) & 255) | (hi << 8)).to(tl.uint16)
                    w = code.to(tl.bfloat16, bitcast=True)
                    v += w.to(tl.float32) * x[None, :]
    a = _halves(v, R, 8)
    b4 = _halves(a, R, 4)
    b2 = _halves(b4, R, 2)
    out = tl.reshape(_halves(b2, R, 1), (R,))
    tl.store(Out + row, out)


def gemv(x, w):
    n, m, k = w.shape
    y = torch.empty((*x.shape[:-1], m * n), device=x.device, dtype=x.dtype)
    if w.bits == 4:
        # R=2 for the head and 8192-channel input projections.
        r = 2 if n in (4, 97) else 4
        stages = 3 if n in (1, 4) else 1
        unroll = 1 if n == 97 else 2
        _affine[(m // r, n)](
            x,
            w.low,
            w.scale,
            w.bias,
            w.column,
            y,
            m,
            k,
            r,
            unroll,
            num_warps=1,
            num_stages=stages,
        )
    else:
        _exact[(m // 2, n)](
            x,
            w.low.view(torch.int32),
            w.high,
            w.tags,
            w.literals.view(torch.int32),
            y,
            m,
            k,
            2,
            2,
            num_warps=1,
            num_stages=1 if n == 97 else 2,
        )
    return y
