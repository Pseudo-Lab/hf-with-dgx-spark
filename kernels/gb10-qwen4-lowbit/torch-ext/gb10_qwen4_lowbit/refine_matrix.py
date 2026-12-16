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
        False,
        True,
    )
    col = tile * N + tl.arange(0, N)
    idx = (e * M + row)[:, None]
    tag = tl.load(
        Tag + idx * (K // 128) + (col // 128)[None, :], mask=valid, other=0
    ).to(tl.int32)
    if Tag.dtype.element_ty == tl.uint8:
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
        start = (idx * (K // 128) + (col // 128)[None, :]) * 3
        a = tl.load(Code + start, mask=valid, other=0)
        b = tl.load(Code + start + 1, mask=valid, other=0)
        c = tl.load(Code + start + 2, mask=valid, other=0)
        d = ((a >> 24) & 255) | (((b >> 24) & 255) << 8) | (((c >> 24) & 255) << 16)
        j = (col // 32 % 4)[None, :]
        code = (
            tl.where(j == 0, a, tl.where(j == 1, b, tl.where(j == 2, c, d))) & 0xFFFFFF
        )
    else:
        mode = (tag & 7) | ((tag >> 12) & 8)
        gain = (tag & 0x7FF8).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        code = tl.load(
            Code + idx * (K // 32) + (col // 32)[None, :], mask=valid, other=0
        )
    diag = tl.load(Diagonals + mode)
    factors = tl.load(Column + e * K + col, mask=valid, other=0.0).to(tl.float32)
    unit = (
        _signs(code, diag, mode, col % 32, Tag.dtype.element_ty == tl.uint8)
        * factors[None, :]
    )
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
    )
    col = tile * N + tl.arange(0, N)
    tl.store(Output + (e * M + row)[:, None] * K + col[None, :], value)


@torch.no_grad()
def restore(w, *, rows=8, width=128, warps=4):
    """Use a single launch, with no intermediate full-size matrix."""
    n, m, k = w._check()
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
    out = torch.empty(b.shape, dtype=torch.bfloat16, device=b.low.device)
    _restore[(m // rows * (k // width), n)](
        b.low,
        b.high,
        b.scale,
        b.bias.view(torch.int32),
        b.column,
        w.code,
        w.tag,
        w.diagonals,
        out,
        m,
        k,
        b.bits,
        rows,
        width,
        num_warps=warps,
    )
    return out
