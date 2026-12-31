"""Read two consecutive W2/W3 values per table access in MMA order."""

import torch
import triton
import triton.language as tl

from .fragments import _inputs, _mma, _mma2, _pair, _scatter


@triton.jit
def _lookup(entry, scale, coeff):
    return tl.inline_asm_elementwise(
        """
    {
        .reg .b16 L0,L1,C0,C1;
        .reg .b32 P0,P1,G0,G1,X,Y;
        .reg .b64 Col,Table,S,Q,Pair;
        mov.b32 {L0,L1},$1;
        mov.b32 {C0,C1},$3;
        cvt.f32.f16 P0,L0;
        cvt.f32.f16 P1,L1;
        cvt.f32.f16 G0,C0;
        cvt.f32.f16 G1,C1;
        mov.b64 Col,{G0,G1};
        mov.b64 Table,{P0,P1};
        mov.b64 S,{$2,$2};
        mul.rn.f32x2 Q,Table,S;
        mul.rn.f32x2 Pair,Q,Col;
        mov.b64 {X,Y},Pair;
        cvt.rn.bf16x2.f32 $0,Y,X;
    }
    """,
        constraints="=r,r,f,r",
        args=[entry, scale, coeff],
        pack=1,
        dtype=tl.int32,
        is_pure=True,
    )


@triton.jit
def _fetch(A, B, C, p: tl.constexpr, bits: tl.constexpr, CYCLIC: tl.constexpr):
    current = _pair(A, B, C, A, p, bits)
    if p == 0:
        if CYCLIC:
            return (current << 4) | (_pair(A, B, C, A, 15, bits) >> (bits * 2 - 4))
        else:
            return current << 4
    elif (p % 8 == 0 and bits == 2) or (p % 5 == 0 and bits == 3):
        prev = _pair(A, B, C, A, p - 1, bits)
        return (current << 4) | (prev >> (bits * 2 - 4))
    elif bits == 2:
        if p < 8:
            return (A >> (4 * p - 4)) & 255
        else:
            return (B >> (4 * p - 36)) & 255
    elif p < 5:
        return (A >> (6 * p - 4)) & 1023
    elif p < 10:
        return (B >> (6 * p - 34)) & 1023
    else:
        return (C >> (6 * p - 64)) & 1023


@triton.jit
def _fast(
    X,
    W,
    H,
    S,
    Dict,
    Col,
    Labels,
    Y,
    N: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    GROUPED: tl.constexpr,
    CYCLIC: tl.constexpr,
    SORTED: tl.constexpr = False,
):
    tid = tl.arange(0, R * 32)
    lane = tid % 4
    block = tl.program_id(0) * R + tid // 32
    r = block * 16 + (tid // 4) % 8
    slot = tl.program_id(1)
    if GROUPED:
        e = tl.load(Labels + slot * 9)
        x = _inputs(Labels + slot * 9, tid, K, SORTED)
    else:
        e = tl.load(Labels + slot).to(tl.int32)
        x = slot // 8 if K == 2048 else slot
    if (e < 0) | (e >= N):
        return
    v0 = tl.full((R * 32,), 0.0, tl.float32)
    v1 = tl.full((R * 32,), 0.0, tl.float32)
    t0 = tl.full((R * 32,), 0.0, tl.float32)
    t1 = tl.full((R * 32,), 0.0, tl.float32)
    for t in range(K // 128):
        row = e * M + r
        group = (e * (M // 16) + block) * (K // 128) + t
        index = group * 128 + tid % 32
        a0 = tl.load(W + index)
        a1 = tl.load(W + index + 32)
        b0 = tl.load(W + index + 64)
        b1 = tl.load(W + index + 96)
        if B == 3:
            side = group * 64 + tid % 32
            c0 = tl.load(H + side)
            c1 = tl.load(H + side + 32)
        else:
            c0 = a0
            c1 = a1
        for j in tl.static_range(128 // G):
            base = row * (K // G) + t * (128 // G) + j
            s0 = tl.load(S + base).to(tl.float32)
            s1 = tl.load(S + base + 8 * (K // G)).to(tl.float32)
            for p in tl.static_range(G // 16):
                off = t * 64 + j * (G // 2) + p * 8 + lane
                x0 = tl.load(X + x * (K // 2) + off)
                x1 = tl.load(X + x * (K // 2) + off + 4)
                f0 = tl.load(Col + e * (K // 2) + off)
                f1 = tl.load(Col + e * (K // 2) + off + 4)
                u = _fetch(a0, b0, c0, j * (G // 8) + 2 * p, B, CYCLIC)
                v = _fetch(a1, b1, c1, j * (G // 8) + 2 * p, B, CYCLIC)
                w = _fetch(a0, b0, c0, j * (G // 8) + 2 * p + 1, B, CYCLIC)
                z = _fetch(a1, b1, c1, j * (G // 8) + 2 * p + 1, B, CYCLIC)
                ma = _lookup(tl.load(Dict + u), s0, f0)
                mb = _lookup(tl.load(Dict + v), s1, f0)
                mc = _lookup(tl.load(Dict + w), s0, f1)
                md = _lookup(tl.load(Dict + z), s1, f1)
                if GROUPED:
                    v0, t0, v1, t1 = _mma2(ma, mb, mc, md, x0, x1, v0, t0, v1, t1)
                else:
                    v0, v1 = _mma(ma, mb, mc, md, x0, x1, v0, v1)
    if GROUPED:
        _scatter(Labels + slot * 9, Y, r, lane, v0, t0, v1, t1, M)
    else:
        tl.store(Y + slot * M + r, v0, mask=lane == 0)
        tl.store(Y + slot * M + r + 8, v1, mask=lane == 0)


def project(x, w, ids, mapped=None, *, out=None):
    from . import front

    if getattr(w, "rust_w3", False) or getattr(w, "rust_w2", False):
        from . import w3

        return w3.project(x, w, ids, mapped, out=out)
    r, stages = 1, 2
    n, m, k = w.shape
    if w.bits == 3 and w.cyclic and w.group == 128:
        front._hit("tc_up" if k == 2048 else "tc_down")
    elif w.bits == 2 and w.cyclic and w.group == 128:
        front._hit("tc2_up" if k == 2048 else "tc2_down")
    y = out if out is not None else x.new_empty((ids.numel(), m))
    _fast[(m // (r * 16), ids.numel())](
        x.view(torch.int32),
        w.low.view(torch.int32),
        w.high.view(torch.int32),
        w.scale,
        w.bias.view(torch.int32),
        w.column.view(torch.int32),
        ids if mapped is None else mapped,
        y,
        n,
        m,
        k,
        w.group,
        w.bits,
        r,
        mapped is not None,
        CYCLIC=w.cyclic,
        SORTED=out is not None,
        num_warps=r,
        num_stages=stages,
    )
    return y
