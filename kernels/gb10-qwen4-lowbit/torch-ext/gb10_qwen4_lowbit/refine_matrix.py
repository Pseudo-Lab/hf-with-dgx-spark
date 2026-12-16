"""A fused Triton decoder with the same BF16 rounding points as the format."""

import torch
import triton
import triton.language as tl

from . import tc_matrix


@triton.jit
def _signs(code, diag, mode, j, TRIM: tl.constexpr):
    u = code.to(tl.uint32)
    h = (
        tl.where((j & 1) != 0, 0xAAAAAAAA, 0).to(tl.uint32)
        ^ tl.where((j & 2) != 0, 0xCCCCCCCC, 0).to(tl.uint32)
        ^ tl.where((j & 4) != 0, 0xF0F0F0F0, 0).to(tl.uint32)
        ^ tl.where((j & 8) != 0, 0xFF00FF00, 0).to(tl.uint32)
        ^ tl.where((j & 16) != 0, 0xFFFF0000, 0).to(tl.uint32)
    )
    parity = u ^ h[None, :]
    if TRIM:
        parity = parity & 0xFFFFFF
    bits = tl.inline_asm_elementwise(
        "popc.b32 $0, $1;",
        constraints="=r,r",
        dtype=tl.int32,
        is_pure=True,
        pack=1,
        args=[parity],
    )
    col = j[None, :]
    flip = ((diag >> col) & 1).to(tl.int32)
    direct = ((code >> col) & 1).to(tl.int32)
    value = 1 - 2 * direct
    if TRIM:
        value = tl.where(col < 24, value, 0)
    size: tl.constexpr = 24 if TRIM else 32
    return tl.where(mode == 0, value, (1 - 2 * flip) * (size - 2 * bits)).to(tl.float32)


# Trim keeps 24 signs per 32. E4 regenerates the other eight by parity.
# H16 stores 22 bits per 32 signs and a tag inside the last word.
PLAIN = tl.constexpr(0)
TRIMMED = tl.constexpr(1)
E4 = tl.constexpr(2)
H16 = tl.constexpr(3)


@triton.jit
def _even4(code):
    x = code.to(tl.uint32)
    a = (x & 0xFFF) | ((x & 0xFFF000) << 4)
    b = (a & 0x003F003F) | ((a & 0x0FC00FC0) << 2)
    c = (b & 0x07070707) | ((b & 0x38383838) << 1)
    return (c | (((c << 1) ^ (c << 2) ^ (c << 3)) & 0x88888888)).to(tl.int32)


@triton.jit
def _compact(Code, Side, group, j, valid, FORMAT: tl.constexpr):
    start = group * 3
    a = tl.load(Code + start, mask=valid, other=0)
    b = tl.load(Code + start + 1, mask=valid, other=0)
    c = tl.load(Code + start + 2, mask=valid, other=0)
    if FORMAT == H16:
        d = ((a >> 22) & 1023) | (((b >> 22) & 1023) << 10) | (((c >> 22) & 3) << 20)
        tag = (c >> 24) & 255
    else:
        d = ((a >> 24) & 255) | (((b >> 24) & 255) << 8) | (((c >> 24) & 255) << 16)
        if FORMAT == E4 and Side.dtype.element_ty == tl.int32:
            packed = tl.load(Side + group // 4, mask=valid, other=0)
            tag = (packed >> (8 * (group % 4))) & 255
        else:
            tag = tl.load(Side + group, mask=valid, other=0).to(tl.int32)
    v = tl.where(j == 0, a, tl.where(j == 1, b, tl.where(j == 2, c, d)))
    if FORMAT == H16:
        lo = tl.load(Side + (v & 2047)).to(tl.int32)
        hi = tl.load(Side + ((v >> 11) & 2047)).to(tl.int32)
        return (lo & 65535) | (hi << 16), tag
    elif FORMAT == E4:
        return _even4(v), tag
    else:
        return v & 0xFFFFFF, tag


@triton.jit
def decode(
    Low,
    High,
    Scale,
    Table,
    Column,
    Code,
    Tag,
    Diagonals,
    e,
    row,
    tile,
    valid,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    FORMAT: tl.constexpr,
    FRAG: tl.constexpr = False,
):
    base = tc_matrix.decode(
        Low,
        High,
        Scale,
        Table,
        Column,
        e,
        row,
        tile,
        valid,
        M,
        K,
        B,
        128,
        R,
        N,
        FRAG,
        True,
    )
    col = tile * N + tl.arange(0, N)
    idx = (e * M + row)[:, None]
    group = idx * (K // 128) + (col // 128)[None, :]
    if FORMAT != PLAIN:
        code, tag = _compact(Code, Tag, group, (col // 32 % 4)[None, :], valid, FORMAT)
        mode = tag & 15
        step = tl.abs(
            tl.load(
                Scale + idx * (K // 128) + (col // 128)[None, :], mask=valid, other=0.0
            ).to(tl.float32)
        )
        alpha: tl.constexpr = 1.0 / 512.0 if B == 3 else 1.0 / 256.0
        gain = (
            step * tl.where(mode == 0, 8.0 * alpha, alpha) * (tag >> 4).to(tl.float32)
        )
    else:
        tag = tl.load(Tag + group, mask=valid, other=0).to(tl.int32)
        mode = (tag & 7) | ((tag >> 12) & 8)
        gain = (tag & 0x7FF8).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        code = tl.load(
            Code + idx * (K // 32) + (col // 32)[None, :], mask=valid, other=0
        )
    diag = tl.load(Diagonals + mode)
    factors = tl.load(Column + e * K + col, mask=valid, other=0.0).to(tl.float32)
    unit = _signs(code, diag, mode, col % 32, FORMAT == TRIMMED) * factors[None, :]
    # Disallow fusion across the two specified scale and sum operations.
    value = tl.inline_asm_elementwise(
        "{ .reg .f32 s; mul.rn.f32 s, $1, $2; add.rn.f32 $0, $3, s; }",
        constraints="=f,f,f,f",
        dtype=tl.float32,
        is_pure=True,
        pack=1,
        args=[gain, unit, base.to(tl.float32)],
    )
    return tl.where(gain == 0.0, base.to(tl.float32), value).to(tl.bfloat16)


@triton.jit
def _restore(
    Low,
    High,
    Scale,
    Table,
    Column,
    Code,
    Tag,
    Diagonals,
    Output,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    FORMAT: tl.constexpr,
):
    e = tl.program_id(1)
    row = tl.program_id(0) // (K // N) * R + tl.arange(0, R)
    tile = tl.program_id(0) % (K // N)
    value = decode(
        Low,
        High,
        Scale,
        Table,
        Column,
        Code,
        Tag,
        Diagonals,
        e,
        row,
        tile,
        True,
        M,
        K,
        B,
        R,
        N,
        FORMAT,
    )
    col = tile * N + tl.arange(0, N)
    tl.store(Output + (e * M + row)[:, None] * K + col[None, :], value)


@torch.no_grad()
def restore(w, *, rows=8, width=128, warps=4):
    """Use a single launch, with no intermediate full-size matrix."""
    from . import parity, refine

    if type(w) not in (parity.Coded, refine.Refined):
        raise TypeError("Expected residual weights")
    n, m, k = w._check()
    if getattr(w, "fragment_words", False):
        raise ValueError("Use Coded.restore for H16 fragment weights")
    b = w.base
    if (
        not b.low.is_cuda
        or type(rows) is not int
        or rows not in (4, 8, 16)
        or type(width) is not int
        or width not in (64, 128, 256)
        or type(warps) is not int
        or warps not in (1, 2, 4, 8)
    ):
        raise ValueError("Unexpected residual launch")
    side = w.tag
    if type(w) is parity.Coded:
        fmt = H16 if w.scheme == "h16" else E4
        if fmt == H16:
            side = parity._book(b.low.device)
    else:
        fmt = TRIMMED if w.trim else PLAIN
    out = torch.empty(b.shape, dtype=torch.bfloat16, device=b.low.device)
    _restore[(m // rows * (k // width), n)](
        b.low,
        b.high,
        b.scale,
        b.bias.view(torch.int32),
        b.column,
        w.code,
        side,
        refine._diagonals(b.low.device),
        out,
        m,
        k,
        b.bits,
        rows,
        width,
        fmt.value,
        num_warps=warps,
    )
    return out
