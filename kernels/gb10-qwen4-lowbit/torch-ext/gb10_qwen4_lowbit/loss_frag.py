"""Lossless BF16 fragments, the same per-128 grid in warp consumption order."""

import torch
import triton
import triton.language as tl

from .fragments import _inputs, _mma, _mma2, _scatter


def transform(w):
    if getattr(w, "fragment_words", False):
        return
    if (
        w.bits != 12
        or getattr(w, "lane_words", False)
        or w.shape[1] % 16
        or w.shape[2] % 128
    ):
        raise ValueError("Expected canonical lossless experts")
    k = w.shape[-1]
    low = (
        w.low.view(-1, 16, k // 128, 8, 2, 4, 2)
        .permute(0, 2, 3, 1, 5, 4, 6)
        .contiguous()
        .view_as(w.low)
    )
    high = (
        w.high.view(torch.uint8)
        .view(-1, 16, k // 128, 4, 4, 4)
        .permute(0, 2, 3, 1, 5, 4)
        .contiguous()
        .view(torch.int32)
        .view_as(w.high)
    )
    tags = w.tags.view(-1, 16, k // 128).transpose(1, 2).contiguous().view_as(w.tags)
    side = (
        w.literals.view(-1, 8, 2, 4, 2).transpose(2, 3).contiguous().view_as(w.literals)
    )
    w.low, w.high, w.tags, w.literals = low, high, tags, side
    w.fragment_words = True


def reference(w, start, end):
    n, m, k = w.shape
    start, end, _ = slice(start, end).indices(n)
    result = torch.empty(
        (max(end - start, 0), m, k), device=w.low.device, dtype=torch.bfloat16
    )
    if start >= end:
        return result
    literal = w.literals.view(-1, 8, 4, 2, 2).transpose(2, 3).reshape(-1, 128)
    shift = 4 * torch.arange(2, device=w.low.device, dtype=torch.int32)
    for dst in result.split(4):
        e = slice(start, start + dst.size(0))
        start += dst.size(0)
        low = w.low.view(n, m // 16, k // 128, 8, 16, 4, 2, 2)[e].permute(
            0, 1, 4, 2, 3, 6, 5, 7
        )
        pairs = (
            w.high.view(torch.uint8)
            .view(n, m // 16, k // 128, 4, 16, 4, 4)[e]
            .permute(0, 1, 4, 2, 3, 6, 5)
        )
        tags = w.tags.view(n, m // 16, k // 128, 16)[e].transpose(2, 3).reshape(-1, 1)
        codes = ((pairs[..., None].int() >> shift) & 15).reshape(-1, 128)
        x = (((codes & 7) + tags) | ((codes & 8) << 4)).byte()
        mask = (tags < 0).flatten()
        x[mask] = literal[-1 - tags.flatten()[mask].long()]
        bits = dst.view(torch.uint8).view(-1, 128, 2)
        bits[..., 0] = low.reshape(-1, 128)
        bits[..., 1] = x
    return result


@triton.jit
def decode(
    Low,
    High,
    Tags,
    Side,
    e,
    row,
    tile,
    valid,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
):
    r = e * M + row
    k = (tile * T) // 16 + tl.arange(0, T // 16)
    g = (r[:, None] // 16) * (K // 128) + k[None, :] // 8
    idx = r[:, None] % 16
    tag = tl.load(Tags + g * 16 + idx, mask=valid, other=0)
    lane = tl.arange(0, 4)[None, None, :]
    s = k[None, :] % 8
    off = idx[:, :, None] * 4 + lane
    lo = tl.load(Low + (g * 512 + s * 64)[:, :, None] + off, mask=valid, other=0)
    high = tl.load(
        High + (g * 256 + (s // 2) * 64)[:, :, None] + off, mask=valid, other=0
    )
    raw = tl.load(
        Side + ((-1 - tag) * 32 + s * 4)[:, :, None] + lane,
        mask=tag[:, :, None] < 0,
        other=0,
    )
    shifts = tl.arange(0, 4)
    lowbytes = (lo[:, :, :, None] >> (shifts[None, None, None, :] * 8)) & 255
    d = high >> ((s % 2) * 16)[:, :, None]
    codes = (d[:, :, :, None] >> (4 * shifts[None, None, None, :])) & 15
    hi = tl.where(
        tag[:, :, None, None] < 0,
        (raw[:, :, :, None] >> (8 * shifts[None, None, None, :])) & 255,
        ((codes & 7) + tag[:, :, None, None]) | ((codes & 8) << 4),
    )
    val = tl.reshape(
        ((hi << 8) | lowbytes).to(tl.uint16).to(tl.bfloat16, bitcast=True),
        (R, T // 16, 4, 2, 2),
    )
    return tl.reshape(tl.permute(val, (0, 1, 3, 2, 4)), (R, T))


@triton.jit
def _perm(a, b, k: tl.constexpr):
    if k:
        return tl.inline_asm_elementwise(
            "prmt.b32 $0, $1, $2, 0x7362;",
            constraints="=r,r,r",
            dtype=tl.int32,
            is_pure=True,
            pack=1,
            args=[a, b],
        )
    else:
        return tl.inline_asm_elementwise(
            "prmt.b32 $0, $1, $2, 0x5140;",
            constraints="=r,r,r",
            dtype=tl.int32,
            is_pure=True,
            pack=1,
            args=[a, b],
        )


@triton.jit
def _code(L, S, H, Tag, idx, lane, p: tl.constexpr, valid):
    lo = tl.load(L + idx, mask=valid, other=0)
    raw = tl.load(S + (-1 - Tag) * 32 + 4 * p + lane, mask=Tag < 0, other=0)
    h = H >> (16 * (p % 2))
    h = ((h & 0xFF00) << 8) | (h & 0xFF)
    h = (h & 0x000F000F) | ((h & 0x00F000F0) << 4)
    high = tl.where(
        Tag < 0, raw, (Tag * 0x01010101 + (h & 0x07070707)) | ((h & 0x08080808) << 4)
    )
    return _perm(lo, high, False), _perm(lo, high, True)


@triton.jit
def _loss(
    X,
    Low,
    High,
    Tags,
    Side,
    Labels,
    Y,
    N: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    U: tl.constexpr,
    GROUPED: tl.constexpr,
):
    tid = tl.arange(0, R * 32)
    lane = tid % 4
    block = tl.program_id(0) * R + (tid // 32)
    r = block * 16 + ((tid // 4) % 8)
    slot = tl.program_id(1)
    if GROUPED:
        e = tl.load(Labels + slot * 9)
        if e < 0:
            return
        x = _inputs(Labels + slot * 9, tid, K)
    else:
        e = tl.load(Labels + slot).to(tl.int32)
        x = slot // 8 if K == 2048 else slot
    valid = (e >= 0) & (e < N)
    c = tl.full((32 * R,), 0.0, tl.float32)
    d = tl.full((32 * R,), 0.0, tl.float32)
    a = tl.full((32 * R,), 0.0, tl.float32)
    b = tl.full((32 * R,), 0.0, tl.float32)
    for i in range(K // (128 * U)):
        for u in tl.static_range(U):
            t = i * U + u
            group = (e * (M // 16) + block) * (K // 128) + t
            tag0 = tl.load(Tags + group * 16 + (tid // 4) % 8, mask=valid, other=0)
            tag1 = tl.load(Tags + group * 16 + (tid // 4) % 8 + 8, mask=valid, other=0)
            for j in tl.static_range(4):
                entry = group * 256 + j * 64 + tid % 32
                h0 = tl.load(High + entry, mask=valid, other=0)
                h1 = tl.load(High + entry + 32, mask=valid, other=0)
                for p in tl.static_range(2):
                    index = group * 512 + (j * 2 + p) * 64 + tid % 32
                    loc = x * (K // 2) + t * 64 + (j * 2 + p) * 8 + lane
                    x0 = tl.load(X + loc)
                    x1 = tl.load(X + loc + 4)
                    ma, mc = _code(Low, Side, h0, tag0, index, lane, j * 2 + p, valid)
                    mb, md = _code(
                        Low, Side, h1, tag1, index + 32, lane, j * 2 + p, valid
                    )
                    if GROUPED:
                        a, c, b, d = _mma2(ma, mb, mc, md, x0, x1, a, c, b, d)
                    else:
                        a, b = _mma(ma, mb, mc, md, x0, x1, a, b)
    if GROUPED:
        _scatter(Labels + slot * 9, Y, r, lane, a, c, b, d, M)
    else:
        tl.store(Y + slot * M + r, a, mask=lane == 0)
        tl.store(Y + slot * M + r + 8, b, mask=lane == 0)


def project(x, w, ids, *, mapped=None):
    n, m, k = w.shape
    y = torch.empty((ids.numel(), m), device=x.device, dtype=x.dtype)
    _loss[(m // 16, ids.numel())](
        x.view(torch.int32),
        w.low.view(torch.int32),
        w.high,
        w.tags,
        w.literals.view(torch.int32),
        ids if mapped is None else mapped,
        y,
        n,
        m,
        k,
        1,
        2,
        mapped is not None,
        num_warps=1,
        num_stages=2 if k == 2048 else 1,
    )
    return y
