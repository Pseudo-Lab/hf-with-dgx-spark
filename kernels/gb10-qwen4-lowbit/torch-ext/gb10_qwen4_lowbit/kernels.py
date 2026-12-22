"""Tightly packed BF16 expert projections. K is always consumed in order."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from . import (
    fragments,
    front,
    loss_frag,
    lossless,
    microscale,
    mixed,
    refine_matrix,
    tc_matrix,
)


@triton.jit
def _matrix(
    Low,
    High,
    Scale,
    Bias,
    Column,
    expert,
    row,
    tile,
    valid,
    M: tl.constexpr,
    K: tl.constexpr,
    FORMAT: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
):
    B: tl.constexpr = FORMAT % 32
    if FORMAT == 2052:
        return microscale.decode(Low, Scale, expert, row, tile, valid, M, K, R, T)
    elif FORMAT >= 256 and FORMAT < 1024:
        return refine_matrix.decode(
            Low,
            High,
            Scale[0],
            Bias[0],
            Column,
            Scale[1],
            Bias[1],
            Bias[2],
            expert,
            row,
            tile,
            valid,
            M,
            K,
            B,
            R,
            T,
            refine_matrix.H16 if FORMAT < 512 else refine_matrix.E4,
            FORMAT % 128 >= 96,
        )
    elif FORMAT >= 64:
        return tc_matrix.decode(
            Low,
            High,
            Scale,
            Bias,
            Column,
            expert,
            row,
            tile,
            valid,
            M,
            K,
            B,
            G,
            R,
            T,
            FORMAT % 128 >= 96,
            FORMAT >= 128,
            FORMAT >= 1024,
        )
    elif B == 12:
        if FORMAT >= 32:
            return loss_frag.decode(
                Low, High, Scale, Bias, expert, row, tile, valid, M, K, R, T
            )
        base = (expert * M + row) * K + tile * T
        return lossless.decode(Low, High, Scale, Bias, base, valid, R, T)
    elif B == 16:
        pos = (expert * M + row)[:, None] * K + tile * T + tl.arange(0, T)[None, :]
        return tl.load(Low + pos, mask=valid, other=0.0)
    else:
        if FORMAT >= 32:
            q = fragments.codes(Low, High, expert, row, tile, valid, M, K, B, R, T)
        else:
            w = (
                (expert * M + row)[:, None] * (K // 8)
                + tile * (T // 8)
                + tl.arange(0, T // 8)[None, :]
            )
            low = tl.load(Low + w, mask=valid, other=0).to(tl.int32)
            lane = tl.arange(0, 8)
            if B == 4:
                q = (low[:, :, None] >> (4 * lane[None, None, :])) & 15
            else:
                q = (low[:, :, None] >> (2 * lane[None, None, :])) & 3
                if B == 3:
                    # Use 16-bit loads for both W3 planes. With an 8-bit operand
                    # the compiler selected a different dot operand layout on GB10.
                    word = tl.load(High + w // 2, mask=valid, other=0).to(tl.int32)
                    high = (word >> ((w & 1) * 8)) & 255
                    q = q | (((high[:, :, None] >> lane[None, None, :]) & 1) << 2)
        col = tile * T + tl.arange(0, T)
        H: tl.constexpr = T // G if T >= G else 1
        S: tl.constexpr = T // H
        meta = (
            (expert * M + row)[:, None] * (K // G)
            + (tile * T) // G
            + tl.arange(0, H)[None, :]
        )
        factor = tl.load(Column + expert * K + col, mask=valid, other=0.0).to(
            tl.float32
        )
        values = tl.reshape(q, (R, H, S)).to(tl.float32)
        if Scale.dtype.element_ty == tl.int16:
            grid = tl.load(Scale + meta, mask=valid, other=0).to(tl.int32)
            unit = Bias + (expert * M + row) * 2
            us = tl.load(unit, mask=valid, other=0.0).to(tl.float32)
            ub = tl.load(unit + 1, mask=valid, other=0.0).to(tl.float32)
            scale = (grid & 255).to(tl.float32) * us[:, None]
            bias = (grid >> 8).to(tl.float32) * ub[:, None]
            values = values - (((1 << B) - 1) * 0.5)
        else:
            scale = tl.load(Scale + meta, mask=valid, other=0.0).to(tl.float32)
            bias = tl.load(Bias + meta, mask=valid, other=0.0).to(tl.float32)
        return (
            tl.reshape(values * scale[:, :, None] + bias[:, :, None], (R, T))
            * factor[None, :]
        ).to(tl.bfloat16)


@triton.jit
def _unpack(
    Low,
    High,
    Scale,
    Bias,
    Column,
    Select,
    Output,
    N: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    INDEXED: tl.constexpr,
):
    slot = tl.program_id(1)
    expert = tl.load(Select + slot) if INDEXED else slot
    valid = (expert >= 0) & (expert < N)
    row = tl.program_id(0) // (K // T) * R + tl.arange(0, R)
    tile = tl.program_id(0) % (K // T)
    value = _matrix(
        Low, High, Scale, Bias, Column, expert, row, tile, valid, M, K, B, G, R, T
    )
    col = tile * T + tl.arange(0, T)
    tl.store(Output + slot * M * K + row[:, None] * K + col[None, :], value)


@triton.jit
def _mm(
    X,
    Low,
    High,
    Scale,
    Bias,
    Column,
    Ids,
    Positions,
    Out,
    N: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    G: tl.constexpr,
    T: tl.constexpr,
    SORTED: tl.constexpr,
):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    first = tl.program_id(1)
    expert = tl.load(Ids + first).to(tl.int32)
    valid = (expert >= 0) & (expert < N)
    if SORTED:
        prev = tl.load(Ids + first - 1, mask=first > 0, other=-1)
        if (first % 16 != 0) & (prev == expert):
            return
        item = first + tl.arange(0, 16)
        allowed = (item < tl.num_programs(1)) & (item // 16 == first // 16)
        live = allowed & (tl.load(Ids + item, mask=allowed, other=-1) == expert)
        slots = tl.load(Positions + item, mask=live, other=0).to(tl.int32)
        src = slots // 8 if K == 2048 else slots
    else:
        src = first // 8 if K == 2048 else first
    acc = tl.full((16, 16), 0.0, tl.float32)
    for tile in range(K // T):
        column = tile * T + tl.arange(0, T)
        matrix = _matrix(
            Low, High, Scale, Bias, Column, expert, row, tile, valid, M, K, B, G, 16, T
        )
        if SORTED:
            v = tl.load(
                X + src[:, None] * K + column[None, :], mask=live[:, None], other=0.0
            )
            rhs = tl.trans(v)
        else:
            v = tl.load(X + src * K + column)
            rhs = tl.broadcast_to(v[:, None], (T, 16))
        acc = tl.dot(matrix, rhs, acc, out_dtype=tl.float32)
    if SORTED:
        tl.store(Out + slots[None, :] * M + row[:, None], acc, mask=live[None, :])
    else:
        n = tl.arange(0, 16)
        tl.store(Out + first * M + row[:, None] + n[None, :], acc, mask=n[None, :] == 0)


def _args(w):
    if isinstance(w, torch.Tensor):
        return w, None, None, None, None
    if type(w) is microscale.Expert:
        w.check()
        return w.low, None, microscale.tables(w.low.device)[0], None, None
    if getattr(w, "scheme", None) is not None:
        return w.projection_args()
    if getattr(w, "trellis", False):
        frag = getattr(w, "fragment_words", False)
        return (
            w.low.view(torch.int32) if frag else w.low,
            w.high.view(torch.int32) if frag else w.high,
            w.scale,
            w.bias.view(torch.int32),
            w.column,
        )
    if w.bits == 12:
        if getattr(w, "fragment_words", False):
            return (
                w.low.view(torch.int32),
                w.high,
                w.tags,
                w.literals.view(torch.int32),
                None,
            )
        return (
            w.low.view(torch.int16),
            w.high,
            w.tags,
            w.literals.view(torch.int16),
            None,
        )
    if getattr(w, "fragment_words", False):
        return (
            w.low.view(torch.int32),
            w.high.view(torch.int32),
            w.scale,
            w.bias,
            w.column,
        )
    return w.low, w.high, w.scale, w.bias, w.column


def unpack(w, selected=None):
    if w.bits == 11 or type(w) is mixed.Expert:
        if selected is not None:
            if not (
                selected.dtype == torch.int64
                and selected.device == w.low.device
                and selected.numel() <= w.shape[0]
            ):
                raise ValueError("Expected at most N expert indices")
            return w.restore().index_select(0, selected.flatten())
        return w.restore()
    if w.bits == 8:
        if selected is not None:
            raise ValueError("Expected a complete dense projection")
        from .symmetric import restore

        return restore(w)
    if getattr(w, "lane_words", False):
        if selected is not None:
            raise ValueError("Expected a complete dense projection")
        from .lanes import restore

        return restore(w)

    r, t, warps = 8, 128, 4
    n, m, k = w.shape
    if selected is not None and (
        selected.device != w.low.device
        or not selected.is_contiguous()
        or selected.dtype != torch.int64
        or selected.numel() > n
    ):
        raise ValueError("Expected at most N contiguous expert indices")
    count = n if selected is None else selected.numel()
    y = torch.empty((count, m, k), dtype=torch.bfloat16, device=w.low.device)
    if count:
        _unpack[(m // r * (k // t), count)](
            *_args(w),
            selected,
            y,
            n,
            m,
            k,
            _format(w)[0],
            w.group,
            r,
            t,
            selected is not None,
            num_warps=warps,
        )
    return y


def _check_projection(w):
    # cuBLAS can choose a different reduction for small test matrices.
    # Keep arbitrary 16-row multiples only for the standalone decoder.
    if getattr(w, "scheme", None) is not None and tuple(w.shape[1:]) not in (
        (1024, 2048),
        (2048, 512),
    ):
        raise ValueError("Expected a Qwen4 expert projection")


def project(x, w, ids, route=None):
    _check_projection(w)
    # The model always supplies the newly allocated gate product here.
    # cuBLAS can change its BF16 reduction on misaligned K=512 inputs.
    if w.shape[-1] == 512 and x.data_ptr() % 16:
        raise ValueError("Expected a 16-byte aligned gate product")
    if w.bits == 11 or type(w) is mixed.Expert:
        return w.project(x, ids)
    if type(w) is microscale.Expert and w.fragment_words:
        if x.data_ptr() % 4:
            x = x.clone(memory_format=torch.contiguous_format)
        return microscale.project(x, w, ids)
    if getattr(w, "scheme", None) is not None and w.fragment_words:
        from . import hproj

        if x.data_ptr() % 4:
            x = x.clone(memory_format=torch.contiguous_format)
        return hproj.project(x, w, ids)
    if (
        getattr(w, "fragment_words", False)
        and route is None
        and not x.storage_offset() % 2
    ):
        if w.bits == 12:
            return loss_frag.project(x, w, ids)
        return fragments.project(x, w, ids)
    n, m, k = w.shape
    # Keep the per-position BF16 result identical to the restored bmm.
    # The 256-wide generic plan failed that test for trellis weights.
    t, stages, warps = (128 if getattr(w, "trellis", False) else 256), 2, 2
    if getattr(w, "scheme", None) is not None:
        # Extra pipeline stages spill on SM121. Keep this reduction at
        # two warps: some wider K groupings change the last BF16 bit.
        t, stages, warps = 128, 1, 2
    elif type(w) is microscale.Expert:
        t, stages, warps = 128, 1, 2
    elif w.bits == 12:
        t, stages, warps = 128, 2, 1
    elif k == 512 and route is None and w.scale.dtype == torch.int16:
        t, warps = 128, 1
    y = torch.empty((ids.numel(), m), dtype=x.dtype, device=x.device)
    labels, pos = route if route is not None else (ids, None)
    _mm[(m // 16, ids.numel())](
        x,
        *_args(w),
        labels,
        pos,
        y,
        n,
        m,
        k,
        _format(w)[0],
        w.group,
        t,
        route is not None,
        num_warps=warps,
        num_stages=stages,
    )
    return y


@triton.jit
def _halves(x, R: tl.constexpr, H: tl.constexpr):
    # First half plus second half, in logical lane order regardless of
    # register layout. A generic reduction changes some final BF16 values.
    left, right = tl.split(tl.permute(tl.reshape(x, (R, 2, H)), (0, 2, 1)))
    return left + right


@triton.jit
def _eight(x):
    even, odd = tl.split(tl.reshape(x, (x.shape[0], x.shape[1], 2, 2, 2)))
    a, b = tl.split(even)
    c, d = tl.split(odd)
    a0, a1 = tl.split(a)
    b0, b1 = tl.split(b)
    c0, c1 = tl.split(c)
    d0, d1 = tl.split(d)
    return (a0, c0, b0, d0, a1, c1, b1, d1)


@triton.jit
def _serial_fma(a, b, acc):
    x = _eight(a)
    y = _eight(b)
    for i in tl.static_range(8):
        acc = tl.fma(x[i], y[i], acc)
    return acc


@triton.jit
def _up_lanes(x, R: tl.constexpr):
    return tl.permute(tl.reshape(x, (R, 8, 16)), (0, 2, 1))


@triton.jit
def _down_lanes(x, R: tl.constexpr):
    return tl.split(tl.permute(tl.reshape(x, (R, 32, 2, 8)), (0, 1, 3, 2)))


@triton.jit
def _single(
    X,
    Low,
    High,
    Scale,
    Bias,
    Column,
    Offsets,
    Jobs,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
):
    # GB10 selects a matrix-vector product for a singleton expert during
    # grouped prefill. Its FP32 reduction differs from decode's batched_mm.
    row = tl.program_id(0) * R + tl.arange(0, R)
    expert = tl.load(Jobs + tl.program_id(1))
    if B >= 1024:  # noqa: SIM102 - compile away the sentinel branch for old layouts
        if expert < 0:
            return
    start = tl.load(Offsets + expert - 1, mask=expert > 0, other=0)
    if B >= 1024:
        # In a packed prefill this is a private slot, not a global
        # expert number. Its start belongs to the full slot above.
        expert = expert & 255
    if K == 2048:
        lanes = tl.full((R, 16), 0.0, tl.float32)
        for t in range(16):
            weight = _matrix(
                Low, High, Scale, Bias, Column, expert, row, t, True, M, K, B, G, R, 128
            )
            vector = tl.load(X + start * K + t * 128 + tl.arange(0, 128))
            a = _up_lanes(weight.to(tl.float32), R)
            b = _up_lanes(tl.broadcast_to(vector[None, :].to(tl.float32), (R, 128)), R)
            lanes = _serial_fma(a, b, lanes)
        acc = lanes
    else:
        weight = _matrix(
            Low, High, Scale, Bias, Column, expert, row, 0, True, M, K, B, G, R, 512
        )
        vector = tl.load(X + start * K + tl.arange(0, 512))
        w0, w1 = _down_lanes(weight.to(tl.float32), R)
        x0, x1 = _down_lanes(
            tl.broadcast_to(vector[None, :].to(tl.float32), (R, 512)), R
        )
        partial = _serial_fma(w0, x0, tl.full((R, 32), 0.0, tl.float32))
        acc = _halves(_serial_fma(w1, x1, partial), R, 16)
    a = _halves(acc, R, 8)
    b = _halves(a, R, 4)
    c = _halves(b, R, 2)
    result = tl.reshape(_halves(c, R, 1), (R,))
    tl.store(Out + start * M + row, result)


@triton.jit
def _short_groups(
    X,
    Low,
    High,
    Scale,
    Bias,
    Column,
    Offsets,
    Jobs,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    G: tl.constexpr,
    T: tl.constexpr,
):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    expert = tl.load(Jobs + tl.program_id(1))
    if B >= 1024:  # noqa: SIM102 - compile away the sentinel branch for old layouts
        if expert < 0:
            return
    start = tl.load(Offsets + expert - 1, mask=expert > 0, other=0)
    end = tl.load(Offsets + expert)
    slot = start + tl.arange(0, 16)
    live = slot < end
    acc = tl.full((16, 16), 0.0, tl.float32)
    for t in range(K // T):
        weight = _matrix(
            Low, High, Scale, Bias, Column, expert, row, t, True, M, K, B, G, 16, T
        )
        v = tl.load(
            X + slot[:, None] * K + t * T + tl.arange(0, T)[None, :],
            mask=live[:, None],
            other=0.0,
        )
        acc = tl.dot(weight, tl.trans(v), acc, out_dtype=tl.float32)
    tl.store(Out + slot[None, :] * M + row[:, None], acc, mask=live[None, :])


def _format(w):
    if isinstance(w, torch.Tensor):
        return 16, 64
    if type(w) is microscale.Expert:
        return microscale.FORMAT, w.group
    # Independent layout flags: fragments 32, trellis 64, circular paths 128.
    # 256 and 512 add a parity residual to the ordinary cyclic layout.
    # 1024 interleaves low and optional high words for W2/W3 vector loads.
    if getattr(w, "scheme", None) is not None:
        fmt = w.bits + 192 + (256 if w.scheme == "h16" else 512)
        return fmt + 32 * w.fragment_words, w.group
    return 1024 * (
        getattr(w, "rust_w3", False) or getattr(w, "rust_w2", False)
    ) + w.bits + (128 if getattr(w, "cyclic", False) else 0) + (
        32 if getattr(w, "fragment_words", False) else 0
    ) + (64 if getattr(w, "trellis", False) else 0), w.group


@triton.jit
def _quarters(x, R: tl.constexpr):
    # Keep the 16-wide tensor core operands intact.
    lo, hi = tl.split(tl.permute(tl.reshape(x, (R, 2, 2, 16)), (0, 3, 1, 2)))
    a, c = tl.split(lo)
    b, d = tl.split(hi)
    return a, b, c, d


@triton.jit
def _combine(a, b, c, count, row, pos, K: tl.constexpr):
    # Each clipped group of 8 token rows x 16 output channels has its own
    # final FP32 add order. Positions are relative to this expert.
    i = pos[None, :] // 8
    j = row[:, None] // 16
    first = tl.where(
        (i % 4) == 1, (a + c) + b, tl.where((i % 4) == 2, (b + c) + a, (a + b) + c)
    )
    second = tl.where(
        i % 2 == j % 2, (a + b) + c, tl.where(i % 2 == 1, (a + c) + b, (b + c) + a)
    )
    if K == 2048:
        return tl.where(
            (count >= 20) & (count <= 32),
            (a + b) + c,
            tl.where((count >= 33) & (count <= 64), second, first),
        )
    else:
        return tl.where(count < 22, second, first)


@triton.jit
def _medium(
    X,
    Low,
    High,
    Scale,
    Bias,
    Column,
    Offsets,
    Jobs,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    U: tl.constexpr,
):
    job = tl.load(Jobs + tl.program_id(1))
    if B >= 1024:  # noqa: SIM102 - compile away the sentinel branch for old layouts
        if job < 0:
            return
    expert = job % 256
    block = (job // 256) * U
    slot_id = expert
    if B >= 1024:
        # bits 0..7 are the expert, 8..15 the local tile, 16..20
        # the private prompt plus one (zero denotes a pooled run).
        # Single-prompt schedules have at most 128 tiles per run.
        block = ((job >> 8) & 255) * U
        slot_id = expert + ((job >> 16) << 8)
    start = tl.load(Offsets + slot_id - 1, mask=slot_id > 0, other=0)
    count = tl.load(Offsets + slot_id) - start
    row = tl.program_id(0) * R + tl.arange(0, R)
    pos = block + tl.arange(0, U)
    slot = start + pos
    a = tl.full((R, U), 0.0, tl.float32)
    b = tl.full((R, U), 0.0, tl.float32)
    c = tl.full((R, U), 0.0, tl.float32)
    for tile in range(K // 64):
        w = _matrix(
            Low, High, Scale, Bias, Column, expert, row, tile, True, M, K, B, G, R, 64
        )
        v = tl.load(
            X + slot[:, None] * K + tile * 64 + tl.arange(0, 64)[None, :],
            mask=pos[:, None] < count,
            other=0.0,
        )
        w0, w1, w2, w3 = _quarters(w, R)
        x0, x1, x2, x3 = _quarters(v, U)
        a = tl.dot(w0, tl.trans(x0), a)
        b = tl.dot(w1, tl.trans(x1), b)
        c = tl.dot(w2, tl.trans(x2), c)
        a = tl.dot(w3, tl.trans(x3), a)
    value = _combine(a, b, c, count, row, pos, K)
    tl.store(Out + slot[None, :] * M + row[:, None], value, mask=pos[None, :] < count)


@triton.jit
def _long(
    X,
    Low,
    High,
    Scale,
    Bias,
    Column,
    Offsets,
    Jobs,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    U: tl.constexpr,
):
    job = tl.load(Jobs + tl.program_id(1))
    if B >= 1024:  # noqa: SIM102 - compile away the sentinel branch for old layouts
        if job < 0:
            return
    expert = job % 256
    block = (job // 256) * U
    slot_id = expert
    if B >= 1024:
        # bits 0..7 are the expert, 8..15 the local tile, 16..20
        # the private prompt plus one (zero denotes a pooled run).
        # Single-prompt schedules have at most 512 tiles per run.
        # Position bit 8 is stored above the five prompt bits.
        block = (((job >> 8) & 255) | ((job >> 13) & 256)) * U
        slot_id = expert + (((job >> 16) & 31) << 8)
    start = tl.load(Offsets + slot_id - 1, mask=slot_id > 0, other=0)
    count = tl.load(Offsets + slot_id) - start
    row = tl.program_id(0) * R + tl.arange(0, R)
    pos = block + tl.arange(0, U)
    slot = start + pos
    acc = tl.full((R, U), 0.0, tl.float32)
    for tile in range(K // 64):
        w = _matrix(
            Low, High, Scale, Bias, Column, expert, row, tile, True, M, K, B, G, R, 64
        )
        v = tl.load(
            X + slot[:, None] * K + tile * 64 + tl.arange(0, 64)[None, :],
            mask=pos[:, None] < count,
            other=0.0,
        )
        acc = tl.dot(w, tl.trans(v), acc)
    tl.store(Out + slot[None, :] * M + row[:, None], acc, mask=pos[None, :] < count)


@triton.jit
def _jobs(
    Counts,
    Offsets,
    Jobs,
    Sizes,
    U: tl.constexpr,
    LU: tl.constexpr,
    Labels=None,
    n=0,
    MAX_ROWS: tl.constexpr = 8192,
    STRIDE: tl.constexpr = 4096,
    Original=None,
    LD: tl.constexpr = 0,
):
    # ceil(total/64) + 255 <= 4351 long tiles at 32768 tokens.
    # Medium tiles are bounded by 3 * 256, other planes by 256.
    # The 256 expert counts fit in a single program. Schedule only live
    # groups. Parallelize long runs by token without splitting reductions.
    experts = tl.arange(0, 256)
    count = tl.load(Counts + experts).to(tl.int32)
    total = tl.sum(count, 0)
    longest = tl.max(count, 0)
    if Labels is not None:
        # The sort is internal. Check both INT64 ends before trusting
        # the histogram of the INT32 conversion. If anything fails,
        # safely cover every row while the host awaits the error flag.
        bad = (tl.load(Labels) < 0) | (tl.load(Labels + n - 1) >= 256)
        bad = bad | (total != n) | (longest > MAX_ROWS)
        fallback = n // 256 + (experts < (n % 256)).to(tl.int32)
        count = tl.where(bad, fallback, count)
        total = tl.where(bad, -1, total)
    tl.store(Offsets + experts, tl.cumsum(count, 0))
    tl.store(Sizes + 6, total)
    tl.store(Sizes + 7, longest)
    # An expert with more than 80 rows uses the sequential kernels
    # even when compaction leaves only a single active assignment.
    group = count
    if Original is not None:
        group = tl.where(count > 0, tl.load(Original + experts), 0)
    for part in tl.static_range(6):
        if part == 0:
            active = group == 1
        elif part == 1:
            active = (group >= 2) & (group <= 16)
        elif part == 2:
            active = (group >= 17) & (group <= 80)
        elif part == 3:
            active = (group >= 17) & (group <= 32)
        elif part == 4:
            active = (group > 80) & (group <= MAX_ROWS)
        else:
            active = (group > 32) & (group <= MAX_ROWS)
        if part < 2:
            length = active.to(tl.int32)
        elif part < 4:
            length = tl.where(active, tl.cdiv(count, U), 0)
        else:
            if part == 5 and LD != 0:
                length = tl.where(active, tl.cdiv(count, LD), 0)
            else:
                length = tl.where(active, tl.cdiv(count, LU), 0)
        index = tl.cumsum(length, 0) - length
        tl.store(Sizes + part, tl.sum(length, 0))
        if part < 2:
            tl.store(Jobs + part * STRIDE + index, experts, mask=active)
        else:
            for step in range(0, tl.max(length, 0), 8):
                pos = step + tl.arange(0, 8)
                code = pos * 256
                if MAX_ROWS > 8192:
                    # Keep the prompt ID in bits 16..20 untouched.
                    code = ((pos & 255) << 8) | ((pos & 256) << 13)
                tl.store(
                    Jobs + part * STRIDE + index[:, None] + pos[None, :],
                    experts[:, None] + code[None, :],
                    mask=pos[None, :] < length[:, None],
                )


def _job_limits(n):
    # For each of 256 experts, jobs 0/1 need at least 1/2 slots.
    # Mid up: 17..32, 33..64 or 65..80 rows yield 1, 2 or 3 jobs.
    # Long up: ceil(r/64) <= r/40 for every r >= 81.
    # Long down: ceil(r/64) <= r/32 for every r >= 33.
    if type(n) is not int or not 0 < n <= 65536:
        raise ValueError("Invalid number of assignments")
    return (
        min(n, 256),
        min(n // 2, 256),
        min(n // 16, 768),
        min(n // 17, 256),
        n // 40,
        n // 32,
        n,
        8192,
    )


def _device_schedule(ids, pending):
    # Private GB10 Rust path only. The callers consume every pending
    # check before returning a result or committing the prompt cache.
    n = ids.numel()
    limits = _job_limits(n)
    labels, indices = ids.flatten().sort()
    counts = torch.histc(labels.int(), bins=256, min=0, max=255)
    offsets = torch.empty_like(counts, dtype=torch.int32)
    sizes = torch.empty(8, dtype=torch.int32, device=ids.device)
    jobs = torch.full((6, 4096), -1, dtype=torch.int32, device=ids.device)
    _jobs[(1,)](counts, offsets, jobs, sizes, 32, 64, labels, n, num_warps=4)
    pending.append(sizes)
    return indices, (offsets, jobs.unbind(), limits, 32, 64)


@dataclass(frozen=True, slots=True)
class _RowTiles:
    """Long tile widths used only by the fused serial BF16 and W3 paths."""

    up: int
    down: int

    def __post_init__(self):
        if any(
            type(x) is not int or x not in (64, 96, 128) for x in (self.up, self.down)
        ):
            raise ValueError("Unsupported long expert tile")


def _long_name(plan, down=False):
    if type(plan) is int and plan == 64:
        return "long"
    if type(plan) is not _RowTiles:
        raise ValueError("Wrong private tile descriptor")
    width = plan.down if down else plan.up
    if type(width) is not int or width not in (64, 96, 128):
        raise ValueError("Invalid long tile")
    return "long" if width == 64 else f"rows{width}"


def _extended_schedule(ids, *, tiles=None):
    """Checked single-prompt plan for long W3/BF16 staging and the row cache."""
    if tiles is not None and type(tiles) is not _RowTiles:
        raise ValueError("Expected an internal long tile pair")
    lower = 8193 if tiles is None else 13
    up = tiles.up if tiles is not None else 64
    down = tiles.down if tiles is not None else 0
    if not (
        ids.ndim == 2
        and ids.size(1) == 8
        and lower <= len(ids) <= 32768
        and ids.is_cuda
        and ids.dtype == torch.int64
        and ids.is_contiguous()
        and not ids.is_neg()
    ):
        raise ValueError(f"Expected {lower}..32768 sets of eight CUDA routes")
    labels, indices = ids.flatten().sort()
    counts = torch.histc(labels.int(), bins=256, min=0, max=255)
    offsets = torch.empty_like(counts, dtype=torch.int32)
    sizes = torch.empty(8, dtype=torch.int32, device=ids.device)
    jobs = torch.empty((6, 4352), dtype=torch.int32, device=ids.device)
    _jobs[(1,)](
        counts,
        offsets,
        jobs,
        sizes,
        32,
        up,
        labels,
        ids.numel(),
        MAX_ROWS=32768,
        STRIDE=4352,
        LD=down,
        num_warps=4,
    )
    summary = sizes.tolist()
    front._hit("job_transfer")
    if summary[6] != ids.numel() or summary[7] > len(ids) or max(summary[:6]) > 4351:
        raise ValueError("Out-of-range expert index or multiplicity")
    return indices, (offsets, jobs.unbind(), summary, 32, tiles or 64)


def schedule(ids, *, checked=False):
    if not 0 < ids.numel() <= 65536:
        raise ValueError("Expected at most 8192 × 8 routes")
    u, lu = 32, 64
    labels, indices = ids.flatten().sort()
    counts = torch.histc(labels.int(), bins=256, min=0, max=255)
    offsets = torch.empty_like(counts, dtype=torch.int32)
    sizes = torch.empty(8, dtype=torch.int32, device=ids.device)
    jobs = torch.empty((6, 4096), dtype=torch.int32, device=ids.device)
    if checked:
        # Validate int64 endpoints before any descriptor dereferences a label.
        _jobs[(1,)](
            counts, offsets, jobs, sizes, u, lu, labels, ids.numel(), num_warps=4
        )
    else:
        _jobs[(1,)](counts, offsets, jobs, sizes, u, lu, num_warps=4)
    summary = sizes.tolist()
    front._hit("job_transfer")
    if summary[6] != ids.numel() or summary[7] > 8192:
        raise ValueError("Out-of-range expert index")
    return indices, (offsets, jobs.unbind(), summary, u, lu)


@triton.jit
def _blocks8(Offsets, Jobs, Map):
    # Expand each sorted run of 2..16 rows into up to two m16n8k16 jobs.
    # The input and output here both follow the flattened sorted order.
    tile = tl.program_id(0)
    expert = tl.load(Jobs + tile // 2)
    # A device-resident queue may have unused groups at its end. Do not
    # access offset[-1] and do not leave a stale expert in the output.
    if expert < 0:
        tl.store(Map + tile * 9, -1)
        tl.store(Map + tile * 9 + 1 + tl.arange(0, 8), -1)
        return
    begin = tl.load(Offsets + expert - 1, mask=expert > 0, other=0) + 8 * (tile % 2)
    end = tl.load(Offsets + expert)
    row = begin + tl.arange(0, 8)
    tl.store(Map + tile * 9, tl.where(begin < end, expert, -1))
    tl.store(Map + tile * 9 + 1 + tl.arange(0, 8), tl.where(row < end, row, -1))


def _short_mma(x, w, ids, offsets, out):
    rows = x.new_empty((ids.numel() * 2, 9), dtype=torch.int32)
    _blocks8[(rows.size(0),)](offsets, ids, rows, num_warps=1)
    from . import tc_project

    tc_project.project(x, w, rows[:, 0], mapped=rows, out=out)


def grouped(x, w, plan, *, clear=False):
    _check_projection(w)
    if getattr(w, "bits", None) == 11 or type(w) is mixed.Expert:
        return w.grouped(x, plan, clear=True) if clear else w.grouped(x, plan)
    offsets, jobs, sizes, u, lu = plan
    _, m, k = w.shape
    bits, g = _format(w)
    y = torch.empty((x.size(0), m), device=x.device, dtype=x.dtype)

    if clear:
        # Skipped tiles may still be read by the elementwise activation or mix.
        y.zero_()
    dispatch = front.packed_dispatch(x, w, plan, y)
    if type(lu) is _RowTiles and dispatch is None:
        raise ValueError("Wide jobs require a matching fused W3 down projection")

    def task(fn, num, rows, nw, ns, *extra):
        if dispatch is not None and sizes[num] and dispatch(num):
            return
        if type(lu) is _RowTiles and num >= 4 and sizes[num]:
            raise RuntimeError("Missing fused W3 job")
        if bits == 44 and sizes[num] and front.group(num, x, w, plan, y):
            return
        if (
            num == 1
            and sizes[1]
            and bits % 1024 < 256
            and bits % 128 >= 96
            and x.is_contiguous()
            and x.storage_offset() % 2 == 0
        ):
            _short_mma(x, w, jobs[1][: sizes[1]], offsets, y)
        elif sizes[num]:
            fn[(m // rows, sizes[num])](
                x,
                *_args(w),
                offsets,
                jobs[num],
                y,
                m,
                k,
                bits,
                g,
                *extra,
                num_warps=nw,
                num_stages=ns,
            )

    if bits == 16:
        task(_single, 0, 4, 4, 1, 4)
        task(_short_groups, 1, 16, 2, 2, 256)
        task(_medium, 2 if k == 2048 else 3, 16, 2, 1, 16, u)
        task(_long, 4 if k == 2048 else 5, 128, 4, 1, 128, lu)
    else:
        task(_single, 0, 4, 1, 1, 4)
        task(_short_groups, 1, 16, 1, 1 if bits >= 64 else 2, 64 if bits >= 64 else 128)
        task(_medium, 2 if k == 2048 else 3, 64, 4, 1, 64, u)
        # The E4 projection with a staged second tile used 106496 B
        # of shared memory, above the 101376 B per-block GB10 limit.
        task(
            _long, 4 if k == 2048 else 5, 64, 2, 1 if bits % 1024 >= 256 else 2, 64, lu
        )
    return y
