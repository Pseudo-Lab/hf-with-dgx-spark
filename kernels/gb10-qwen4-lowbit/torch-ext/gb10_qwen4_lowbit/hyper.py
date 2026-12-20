"""Single-token projections for Qwen4's four-stream residual mixer.

The 8192 -> 256 reduction is split into 43 *rounded* partials on this
cuBLAS backend. A single FP32 accumulator can produce different BF16 bits.
"""

import torch
import triton
import triton.language as tl

from .fragments import _bf16, _mma, _mma2
from .kernels import _args, _matrix
from .loss_frag import _perm
from .symmetric import pair as _pair8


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
    if getattr(w, "fragment_words", False):
        # Warp loads use two BF16 lanes per 32-bit word.
        if x.storage_offset() % 2:
            x = x.clone(memory_format=torch.contiguous_format)
        return block(x, w).reshape(*x.shape[:-1], m)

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


@triton.jit
def _activation(Partials, Y, Table):
    r = tl.program_id(0) * 32 + tl.arange(0, 32)
    i = (r % 256) + (r // 256) * 43 * 256
    a = tl.load(Partials + i).to(tl.float32)
    for p in tl.static_range(1, 43):
        a += tl.load(Partials + i + p * 256).to(tl.float32)
    shift = (
        (a.to(tl.bfloat16).to(tl.float32) * 0.25)
        .to(tl.bfloat16)
        .to(tl.uint16, bitcast=True)
        .to(tl.int32)
    )
    tl.store(Y + r, tl.load(Table + shift))


@triton.jit
def _raw(W, L, tag, word, loc, chunk, lane, index: tl.constexpr, valid):
    low = tl.load(W + loc, mask=valid, other=0)
    raw = tl.load(
        L + (-1 - tag) * 32 + chunk * 8 + 4 * index + lane, mask=tag < 0, other=0
    )
    d = (word >> (index * 16)) & 65535
    u = ((d & 0xFF00) << 8) | (d & 255)
    u = (u & 0x000F000F) | ((u & 0x00F000F0) << 4)
    high = tl.where(
        tag < 0, raw, (tag * 0x01010101 + (u & 0x07070707)) | ((u & 0x08080808) << 4)
    )
    return _perm(low, high, False), _perm(low, high, True)


@triton.jit
def _hcproj(
    X,
    Weights,
    High,
    Scale,
    Bias,
    Col,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    NT: tl.constexpr,
):
    tid = tl.arange(0, 32 * R)
    row = tid // 4 % 8
    lane = tid % 4
    block = tl.program_id(0) * R + tid // 32
    pos = tl.program_id(1)
    r = block * 16 + row
    # mma m16n8k16 returns two columns per lane. Repeat the input
    # across unused columns and store only the real candidate positions.
    if NT > 1:
        laneadd = (row % NT) * (K // 2)
    else:
        laneadd = 0
    s0 = tl.full((R * 32,), 0.0, tl.float32)
    t0 = tl.full((R * 32,), 0.0, tl.float32)
    s1 = tl.full((R * 32,), 0.0, tl.float32)
    t1 = tl.full((R * 32,), 0.0, tl.float32)
    if NT > 8:
        second = (8 + row % (NT - 8)) * (K // 2)
        z0 = tl.full((R * 32,), 0.0, tl.float32)
        u0 = tl.full((R * 32,), 0.0, tl.float32)
        z1 = tl.full((R * 32,), 0.0, tl.float32)
        u1 = tl.full((R * 32,), 0.0, tl.float32)
    C: tl.constexpr = 6 if K == 8192 else 8
    P: tl.constexpr = 43 if K == 8192 else 1
    for j in tl.static_range(C):
        chunk = pos * C + j
        valid = chunk < K // 32
        group = block * (K // 128) + chunk // 4
        sl = chunk % 4
        slot = group * 256 + sl * 64 + tid % 32
        if B == 4:
            a0 = tl.load(Weights + slot, mask=valid, other=0)
            a1 = tl.load(Weights + slot + 32, mask=valid, other=0)
            idx = r * (K // 32) + chunk
            h0 = tl.load(Scale + idx, mask=valid, other=0.0).to(tl.float32)
            h1 = tl.load(Scale + idx + 8 * (K // 32), mask=valid, other=0.0).to(
                tl.float32
            )
            l0 = tl.load(Bias + idx, mask=valid, other=0.0).to(tl.float32)
            l1 = tl.load(Bias + idx + 8 * (K // 32), mask=valid, other=0.0).to(
                tl.float32
            )
        elif B == 8:
            scale0 = tl.load(Scale + group * 16 + row, mask=valid, other=0.0).to(
                tl.float32
            )
            scale1 = tl.load(Scale + group * 16 + row + 8, mask=valid, other=0.0).to(
                tl.float32
            )
        else:
            tag0 = tl.load(Scale + group * 16 + row, mask=valid, other=0)
            tag1 = tl.load(Scale + group * 16 + row + 8, mask=valid, other=0)
            e0 = tl.load(High + slot, mask=valid, other=0)
            e1 = tl.load(High + slot + 32, mask=valid, other=0)
        for i in tl.static_range(2):
            off = chunk * 16 + i * 8 + lane
            x0 = tl.load(X + laneadd + off, mask=valid, other=0)
            x1 = tl.load(X + laneadd + off + 4, mask=valid, other=0)
            if B == 4:
                c0 = tl.load(Col + off, mask=valid, other=0)
                c1 = tl.load(Col + off + 4, mask=valid, other=0)
                ma = _bf16(a0 >> (16 * i), h0, l0, c0, 4, False)
                mb = _bf16(a1 >> (16 * i), h1, l1, c0, 4, False)
                mc = _bf16(a0 >> (16 * i + 8), h0, l0, c1, 4, False)
                md = _bf16(a1 >> (16 * i + 8), h1, l1, c1, 4, False)
            elif B == 8:
                ptr = group * 512 + sl * 128 + i * 64 + tid % 32
                packed0 = tl.load(Weights + ptr, mask=valid, other=0)
                packed1 = tl.load(Weights + ptr + 32, mask=valid, other=0)
                ma, mc = _pair8(packed0, scale0, 0), _pair8(packed0, scale0, 1)
                mb, md = _pair8(packed1, scale1, 0), _pair8(packed1, scale1, 1)
            else:
                ptr = group * 512 + sl * 128 + i * 64 + tid % 32
                ma, mc = _raw(Weights, Bias, tag0, e0, ptr, sl, lane, i, valid)
                mb, md = _raw(Weights, Bias, tag1, e1, ptr + 32, sl, lane, i, valid)
            if NT > 1:
                s0, t0, s1, t1 = _mma2(ma, mb, mc, md, x0, x1, s0, t0, s1, t1)
            else:
                s0, s1 = _mma(ma, mb, mc, md, x0, x1, s0, s1)
            if NT > 8:
                q0 = tl.load(X + second + off, mask=valid, other=0)
                q1 = tl.load(X + second + off + 4, mask=valid, other=0)
                z0, u0, z1, u1 = _mma2(ma, mb, mc, md, q0, q1, z0, u0, z1, u1)
    dest = pos * M + r
    if NT > 8:
        addr = Out + 8 * P * M + P * M * (lane * 2) + dest
        tl.store(addr, z0, mask=lane * 2 < NT - 8)
        tl.store(addr + 8, z1, mask=lane * 2 < NT - 8)
        tl.store(addr + P * M, u0, mask=lane * 2 + 1 < NT - 8)
        tl.store(addr + P * M + 8, u1, mask=lane * 2 + 1 < NT - 8)
    tl.store(Out + P * M * (lane * 2) + dest, s0, mask=lane * 2 < NT)
    tl.store(Out + P * M * (lane * 2) + dest + 8, s1, mask=lane * 2 < NT)
    if NT > 1:
        tl.store(Out + P * M * (lane * 2 + 1) + dest, t0, mask=lane * 2 + 1 < NT)
        tl.store(Out + P * M * (lane * 2 + 1) + dest + 8, t1, mask=lane * 2 + 1 < NT)


def block(x, w, act=None, *, partials=False):
    _, m, k = w.shape
    n = x.numel() // k
    if not (
        1 <= n <= 16
        and x.is_contiguous()
        and x.shape[-1] == k
        and not x.is_neg()
        and getattr(w, "fragment_words", False)
    ):
        raise ValueError("Expected one to sixteen HC rows in fragment order")
    r = 1
    if w.bits == 4:
        args = (w.low, None, w.scale, w.bias, w.column.view(torch.int32))
    elif w.bits == 8:
        args = (w.low.view(torch.int32), None, w.scale, None, None)
    else:
        args = (
            w.low.view(torch.int32),
            w.high,
            w.tags,
            w.literals.view(torch.int32),
            None,
        )
    y = x.new_empty((n, 1, m))
    down = k == 8192
    intermediate = x.new_empty((n, 43, m)) if down else y
    _hcproj[(m // (16 * r), 43 if down else 1)](
        x.view(torch.int32),
        *args,
        intermediate,
        m,
        k,
        w.bits,
        r,
        n,
        num_warps=r,
        num_stages=1,
    )
    if partials:
        if not down or act is not None:
            raise ValueError("Use only raw K192 pieces of the down projection")
        return intermediate
    if down:
        if act is not None:
            _activation[(8 * n,)](
                intermediate, y, act, num_warps=1, enable_fp_fusion=False
            )
        else:
            for slot in range(n):
                _finish[(8,)](intermediate[slot], y[slot], num_warps=1)
    return y
