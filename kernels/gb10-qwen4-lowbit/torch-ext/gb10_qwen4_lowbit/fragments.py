"""GB10 packed MoE fragments. Each 16 x 128 tile follows one MMA warp.

Each lane reads pairs from columns (2 * lane) mod 8. For each row a lane
owns 16 pairs. W2 uses two 32-bit words, W3 three, W4 four. W3 stores
five complete pairs in each word and distributes the final pair over the
unused two high bits of all three. No alignment bytes or duplicate planes.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _reorder(L, H, W, Side, K: tl.constexpr, B: tl.constexpr):
    tile = tl.program_id(0)
    u = tl.arange(0, 64)
    lane = u % 4
    group = tile % (K // 128)
    first = (tile // (K // 128) * 16 + u // 4) * (K // 8) + group * 16
    a = tl.full((64,), 0, tl.int32)
    b = tl.full((64,), 0, tl.int32)
    c = tl.full((64,), 0, tl.int32)
    d = tl.full((64,), 0, tl.int32)
    for j in tl.static_range(16):
        loc = first + j
        raw = tl.load(L + loc).to(tl.int32)
        if B == 4:
            v = (raw >> (8 * lane)) & 255
            if j < 4:
                a = a | (v << (8 * j))
            elif j < 8:
                b = b | (v << (8 * (j - 4)))
            elif j < 12:
                c = c | (v << (8 * (j - 8)))
            else:
                d = d | (v << (8 * (j - 12)))
        elif B == 3:
            x = (raw >> (4 * lane)) & 15
            y = (tl.load(H + loc // 2).to(tl.int32) >> (8 * (j % 2) + 2 * lane)) & 3
            v = (x & 3) | ((x & 12) << 1) | ((y & 1) << 2) | ((y & 2) << 4)
            if j < 5:
                a = a | (v << (6 * j))
            elif j < 10:
                b = b | (v << (6 * (j - 5)))
            elif j < 15:
                c = c | (v << (6 * (j - 10)))
            else:
                a = a | ((v & 3) << 30)
                b = b | (((v >> 2) & 3) << 30)
                c = c | (((v >> 4) & 3) << 30)
        else:
            v = (raw >> (4 * lane)) & 15
            if j < 8:
                a = a | (v << (4 * j))
            else:
                b = b | (v << (4 * (j - 8)))
    base = tile * (256 if B == 4 else 128) + u
    tl.store(W + base, a)
    tl.store(W + base + 64, b)
    if B == 3:
        tl.store(Side + tile * 64 + u, c)
    elif B == 4:
        tl.store(W + base + 128, c)
        tl.store(W + base + 192, d)


def transform(w):
    if getattr(w, "fragment_words", False):
        return
    if (
        w.bits not in (2, 3, 4)
        or getattr(w, "lane_words", False)
        or w.shape[1] % 16
        or w.shape[2] % 128
    ):
        raise ValueError("Expected canonical W2-W4 matrices with 16 x 128 tiles")
    n, m, k = w.shape
    low = torch.empty_like(w.low)
    high = torch.empty_like(w.high)
    _reorder[(n * m * k // 2048,)](
        w.low,
        w.high,
        low.view(torch.int32),
        high.view(torch.int32),
        k,
        w.bits,
        num_warps=2,
    )
    w.low, w.high = low, high
    w.fragment_words = True


def reference(w, start, end):
    """An independent, eager PyTorch inverse for the packed pairs."""
    _, m, k = w.shape
    b = w.bits
    device = w.low.device

    def planes(x, size):
        values = x[start:end].view(torch.int32)
        if getattr(w, "rust_w3", False) or getattr(w, "rust_w2", False):
            values = values.view(-1, 32, size).transpose(1, 2).contiguous()
        return values

    x = planes(w.low, 4).reshape(-1, 4 if b == 4 else 2, 16, 4)
    if b == 3:
        high = planes(w.high, 2).reshape(-1, 1, 16, 4)
        words = torch.cat([x, high], 1).permute(0, 2, 3, 1)
        shifts = torch.arange(5, device=device, dtype=torch.int32) * 6
        front = ((words[..., None] >> shifts) & 63).flatten(-2)
        last = (
            ((words >> 30) & 3)
            << (2 * torch.arange(3, device=device, dtype=torch.int32))
        ).sum(-1, keepdim=True, dtype=torch.int32)
        pairs = torch.cat((front, last), -1)
    else:
        shifts = torch.arange(16 // b, device=device, dtype=torch.int32) * (2 * b)
        pairs = (
            (x.permute(0, 2, 3, 1)[..., None] >> shifts) & ((1 << (2 * b)) - 1)
        ).flatten(-2)
    codes = torch.stack((pairs & ((1 << b) - 1), pairs >> b), dim=-1)
    return (
        codes.reshape(-1, k // 128, 16, 4, 16, 2)
        .permute(0, 2, 1, 4, 3, 5)
        .reshape(-1, m, k)
    )


@triton.jit
def codes(
    W,
    H,
    e,
    row,
    tile,
    valid,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
):
    # Prefill reads the same bytes as decode and reconstructs row-major tiles.
    N: tl.constexpr = max(1, T // 128)
    S: tl.constexpr = T // N
    r = e * M + row
    block = (
        (r[:, None] // 16) * (K // 128) + (tile * T) // 128 + tl.arange(0, N)[None, :]
    )
    off = (r % 16)[:, None, None] * 4 + tl.arange(0, 4)[None, None, :]
    ptr = block[:, :, None] * (256 if B == 4 else 128) + off
    a = tl.load(W + ptr, mask=valid, other=0)
    b = tl.load(W + ptr + 64, mask=valid, other=0)
    j = tl.arange(0, S // 8)[None, None, :, None] + (tile * T % 128) // 8
    if B == 3:
        c = tl.load(H + block[:, :, None] * 64 + off, mask=valid, other=0)
        source = tl.where(
            j < 5,
            a[:, :, None, :],
            tl.where(j < 10, b[:, :, None, :], c[:, :, None, :]),
        )
        end = ((a >> 30) & 3) | (((b >> 30) & 3) << 2) | (((c >> 30) & 3) << 4)
        pairs = tl.where(j == 15, end[:, :, None, :], (source >> ((j % 5) * 6)) & 63)
    elif B == 2:
        source = tl.where(j < 8, a[:, :, None, :], b[:, :, None, :])
        pairs = (source >> (4 * (j % 8))) & 15
    else:
        c = tl.load(W + ptr + 128, mask=valid, other=0)
        d = tl.load(W + ptr + 192, mask=valid, other=0)
        source = tl.where(
            j < 8,
            tl.where(j < 4, a[:, :, None, :], b[:, :, None, :]),
            tl.where(j < 12, c[:, :, None, :], d[:, :, None, :]),
        )
        pairs = (source >> (8 * (j % 4))) & 255
    return tl.reshape(tl.join(pairs & ((1 << B) - 1), pairs >> B), (R, T))


@triton.jit
def _pair(word0, word1, word2, word3, p: tl.constexpr, B: tl.constexpr):
    if B == 4:
        if p < 4:
            return (word0 >> (p * 8)) & 255
        elif p < 8:
            return (word1 >> ((p - 4) * 8)) & 255
        elif p < 12:
            return (word2 >> ((p - 8) * 8)) & 255
        else:
            return (word3 >> ((p - 12) * 8)) & 255
    elif B == 3:
        if p == 15:
            return (
                ((word0 >> 30) & 3)
                | (((word1 >> 30) & 3) << 2)
                | (((word2 >> 30) & 3) << 4)
            )
        elif p < 5:
            return (word0 >> (6 * p)) & 63
        elif p < 10:
            return (word1 >> (6 * (p - 5))) & 63
        else:
            return (word2 >> (6 * (p - 10))) & 63
    elif p < 8:
        return (word0 >> (4 * p)) & 15
    else:
        return (word1 >> (4 * (p - 8))) & 15


@triton.jit
def _mma(a, b, c, d, x, y, s, t):
    # Replicate the vector across eight output columns. Lane 0 in each
    # four-lane group owns one value in each half of the 16-row output.
    return tl.inline_asm_elementwise(
        """
    {
        .reg .f32 unused0, unused1;
        mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
        {$0, unused0, $1, unused1}, {$2, $3, $4, $5}, {$6, $7}, {$8, $8, $9, $9};
    }""",
        constraints="=f,=f,r,r,r,r,r,r,f,f",
        dtype=(tl.float32, tl.float32),
        is_pure=True,
        pack=1,
        args=[a, b, c, d, x, y, s, t],
    )


@triton.jit
def _mma2(a, b, c, d, x, y, s0, t0, s1, t1):
    return tl.inline_asm_elementwise(
        """
    {
      mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
      {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};
    }
    """,
        constraints="=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        args=[a, b, c, d, x, y, s0, t0, s1, t1],
        is_pure=True,
        pack=1,
    )


@triton.jit
def _bf16(v, S, B, C, bits: tl.constexpr, cp: tl.constexpr):

    # Around 2**22 adjacent FP32 values are 0.5 apart. Two low
    # mantissa units per code construct the exact integer (or centered
    # half-integer) after a single subtraction. No rounding is discarded.
    middle: tl.constexpr = ((1 << bits) - 1) if cp else 0
    mask: tl.constexpr = (1 << bits) - 1
    a = (v & mask) * 2
    b = ((v >> bits) & mask) * 2
    x = (a | 0x4A800000).to(tl.float32, bitcast=True)
    y = (b | 0x4A800000).to(tl.float32, bitcast=True)
    mid = 4194304.0 + middle * 0.5
    x = x - mid
    y = y - mid
    return tl.inline_asm_elementwise(
        """
    {
        .reg .b32 F0,F1,P0,P1;
        .reg .b16 Q0,Q1;
        .reg .b64 U,V,A,Z,H,T;
        mov.b32 {Q0,Q1},$5;
        cvt.f32.f16 F0,Q0;
        cvt.f32.f16 F1,Q1;
        mov.b64 U,{$1,$2};
        mov.b64 V,{F0,F1};
        mov.b64 A,{$3,$3};
        mov.b64 Z,{$4,$4};
        fma.rn.f32x2 H,U,A,Z;
        mul.rn.f32x2 T,H,V;
        mov.b64 {P0,P1},T;
        cvt.rn.bf16x2.f32 $0,P1,P0;
    }
    """,
        constraints="=r,f,f,f,f,r",
        args=[x, y, S, B, C],
        pack=1,
        dtype=tl.int32,
        is_pure=True,
    )


@triton.jit
def _coalesce(Labels, Index, D: tl.constexpr):
    # The router returns distinct expert IDs per token. Store the original
    # slot of this expert in each of the eight possible positions, or -1.
    slot = tl.program_id(0)
    expert = tl.load(Labels + slot).to(tl.int32)
    col = tl.arange(0, 8)
    i = col[:, None] * 8 + col[None, :]
    same = tl.load(Labels + i, mask=i < D * 8, other=-1).to(tl.int32) == expert
    slots = tl.max(tl.where(same, i, -1), 1)
    first = tl.min(tl.where(slots >= 0, slots, 64), 0)
    tl.store(Index + slot * 9, tl.where(first == slot, expert, -1))
    tl.store(Index + slot * 9 + 1 + col, slots)


def coalesce(labels):
    n = labels.size(0)
    if not (
        2 <= n <= 8
        and labels.shape == (n, 8)
        and labels.dtype == torch.int64
        and labels.is_cuda
        and labels.is_contiguous()
        and not labels.is_neg()
    ):
        raise ValueError("Expected 2 to 8 contiguous sets of unique routed expert IDs")
    out = labels.new_empty((n * 8, 9), dtype=torch.int32)
    _coalesce[(n * 8,)](labels, out, n, num_warps=1)
    return out


@triton.jit
def _inputs(Map, tid, K: tl.constexpr, SORTED: tl.constexpr = False):
    position = (tid // 4) % 8
    # Unused MMA columns read the first input, never an out-of-range row.
    # Only the indicated original slot can be written to the output.
    slot = tl.maximum(0, tl.load(Map + 1 + position))
    return slot // 8 if K == 2048 and not SORTED else slot


@triton.jit
def _scatter(Map, Y, r, lane, a, b, c, d, M: tl.constexpr):
    u = tl.load(Map + 1 + lane * 2)
    v = tl.load(Map + 2 + lane * 2)
    tl.store(Y + u * M + r, a, mask=u >= 0)
    tl.store(Y + u * M + r + 8, c, mask=u >= 0)
    tl.store(Y + v * M + r, b, mask=v >= 0)
    tl.store(Y + v * M + r + 8, d, mask=v >= 0)


@triton.jit
def _apply(
    X,
    W,
    H,
    Scale,
    Bias,
    Col,
    Labels,
    Y,
    N: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
    CP: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
):
    tid = tl.arange(0, R * 32)
    lane = tid % 4
    block = tl.program_id(0) * R + (tid // 32)
    r = block * 16 + ((tid // 4) % 8)
    slot = tl.program_id(1)
    if M == 2560:
        e = slot
        x = (tid // 4) % 8 % D
        valid = True
    elif D > 1:
        e = tl.load(Labels + slot * 9)
        if e < 0:
            return
        valid = e < N
        x = _inputs(Labels + slot * 9, tid, K)
    else:
        e = tl.load(Labels + slot).to(tl.int32)
        valid = (e >= 0) & (e < N)
        x = slot // 8 if K == 2048 else slot
    v0 = tl.full((R * 32,), 0.0, tl.float32)
    v1 = tl.full((R * 32,), 0.0, tl.float32)
    t0 = tl.full((R * 32,), 0.0, tl.float32)
    t1 = tl.full((R * 32,), 0.0, tl.float32)
    idx = e * M + r
    if CP:
        sb0 = tl.load(Bias + idx, mask=valid, other=0)
        sb1 = tl.load(Bias + idx + 8, mask=valid, other=0)
        ds0 = sb0.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        db0 = (sb0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        ds1 = sb1.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        db1 = (sb1 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    for t in range(K // 128):
        group = (e * (M // 16) + block) * (K // 128) + t
        low = group * (256 if B == 4 else 128) + tid % 32
        a0 = tl.load(W + low, mask=valid, other=0)
        a1 = tl.load(W + low + 32, mask=valid, other=0)
        b0 = tl.load(W + low + 64, mask=valid, other=0)
        b1 = tl.load(W + low + 96, mask=valid, other=0)
        if B == 3:
            side = group * 64 + tid % 32
            c0 = tl.load(H + side, mask=valid, other=0)
            c1 = tl.load(H + side + 32, mask=valid, other=0)
        elif B == 4:
            c0 = tl.load(W + low + 128, mask=valid, other=0)
            c1 = tl.load(W + low + 160, mask=valid, other=0)
        else:
            c0 = a0
            c1 = a1
        if B == 4:
            d0 = tl.load(W + low + 192, mask=valid, other=0)
            d1 = tl.load(W + low + 224, mask=valid, other=0)
        else:
            d0 = a0
            d1 = a1
        for j in tl.static_range(128 // G):
            base = idx * (K // G) + t * (128 // G) + j
            g0 = tl.load(Scale + base, mask=valid, other=0)
            g1 = tl.load(Scale + base + 8 * (K // G), mask=valid, other=0)
            if CP:
                s0 = (g0 & 255).to(tl.float32) * ds0
                s1 = (g1 & 255).to(tl.float32) * ds1
                z0 = (g0 >> 8).to(tl.float32) * db0
                z1 = (g1 >> 8).to(tl.float32) * db1
            else:
                s0 = g0.to(tl.float32)
                s1 = g1.to(tl.float32)
                z0 = tl.load(Bias + base, mask=valid, other=0.0).to(tl.float32)
                z1 = tl.load(Bias + base + 8 * (K // G), mask=valid, other=0.0).to(
                    tl.float32
                )
            for p in tl.static_range(G // 16):
                off = t * 64 + j * (G // 2) + p * 8 + lane
                x0 = tl.load(X + x * (K // 2) + off)
                x1 = tl.load(X + x * (K // 2) + off + 4)
                f0 = tl.load(Col + e * (K // 2) + off, mask=valid, other=0)
                f1 = tl.load(Col + e * (K // 2) + off + 4, mask=valid, other=0)
                u = _pair(a0, b0, c0, d0, j * (G // 8) + 2 * p, B)
                v = _pair(a1, b1, c1, d1, j * (G // 8) + 2 * p, B)
                w = _pair(a0, b0, c0, d0, j * (G // 8) + 2 * p + 1, B)
                z = _pair(a1, b1, c1, d1, j * (G // 8) + 2 * p + 1, B)
                ma = _bf16(u, s0, z0, f0, B, CP)
                mb = _bf16(v, s1, z1, f0, B, CP)
                mc = _bf16(w, s0, z0, f1, B, CP)
                md = _bf16(z, s1, z1, f1, B, CP)
                if D > 1:
                    v0, t0, v1, t1 = _mma2(ma, mb, mc, md, x0, x1, v0, t0, v1, t1)
                else:
                    v0, v1 = _mma(ma, mb, mc, md, x0, x1, v0, v1)
    if M != 2560 and D > 1:
        _scatter(Labels + slot * 9, Y, r, lane, v0, t0, v1, t1, M)
    else:
        idx = slot * M + r + lane * 2 * N * M
        tl.store(Y + idx, v0, mask=lane * 2 < D)
        tl.store(Y + idx + 8, v1, mask=lane * 2 < D)
        if D > 1:
            tl.store(Y + idx + N * M, t0, mask=lane * 2 + 1 < D)
            tl.store(Y + idx + N * M + 8, t1, mask=lane * 2 + 1 < D)


def project(x, w, ids, *, mapped=None):
    if getattr(w, "trellis", False):
        from . import tc_project

        return tc_project.project(x, w, ids, mapped)
    n, m, k = w.shape
    compact = w.scale.dtype == torch.int16
    if ids is None:
        d = x.numel() // k
        if (n, m, k) != (97, 2560, 2048) or not 1 <= d <= 7:
            raise ValueError("Expected the draft head")
        slots = n
        out = x.new_empty((d, n * m))
    else:
        d = 1 if mapped is None else 8
        slots = ids.numel()
        out = x.new_empty((slots, m))
    bias = w.bias.view(torch.int32) if compact else w.bias
    _apply[(m // 16, slots)](
        x.view(torch.int32),
        w.low.view(torch.int32),
        w.high.view(torch.int32),
        w.scale,
        bias,
        w.column.view(torch.int32),
        ids if mapped is None else mapped,
        out,
        n,
        m,
        k,
        w.group,
        w.bits,
        compact,
        1,
        d,
        num_warps=1,
        num_stages=2,
    )
    return out
