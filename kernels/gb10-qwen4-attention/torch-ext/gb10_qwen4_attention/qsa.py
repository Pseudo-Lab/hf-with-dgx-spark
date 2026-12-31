"""Qwen4 sparse attention index selection with PyTorch tie breaking."""

import torch
import triton
import triton.language as tl


@triton.jit
def _maximum(a, b):
    return tl.maximum(a, b)


@triton.jit(do_not_specialize=["length", "queries"])
def _limits(Mask, Limits, length, queries, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    Mask += row * (length + 1)
    Limits += row * queries
    i = tl.arange(0, BLOCK)
    here = tl.load(Mask + length - queries + i + 1, mask=i < queries, other=0)
    prev = tl.load(Mask + length - queries + i, mask=i < queries, other=0)
    delta = here - prev
    count = tl.where(delta == 0, 0, here)
    start = tl.associative_scan(tl.where(delta > 1, count - 1, 0), 0, _maximum)
    tl.store(Limits + i, (start >> 2), mask=i < queries)
    tl.store(Limits + tl.num_programs(0) * queries + i, count, mask=i < queries)


@triton.jit(do_not_specialize=["queries", "width"])
def _mask_scores(Scores, Limits, Out, queries, width, BLOCK: tl.constexpr):
    q = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    first = tl.load(Limits + q)
    end = tl.load(Limits + queries + q) >> 2
    off = q * width + i
    score = tl.load(
        Scores + off, mask=(i < width) & (i >= first) & (i < end), other=-float("inf")
    )
    tl.store(Out + off, score, mask=i < width)


@triton.jit
def _upper_bound(Mask, rank, length, row):
    # searchsorted(...,right=True), one shared search depth for every lane.
    prefix = tl.load(Mask).to(tl.int32)
    Mask += row * (length + 1)
    lo = tl.full(rank.shape, 0, tl.int32)
    stride = length + 1
    while stride > 0:
        mid = lo + stride // 2
        value = tl.load(Mask + mid, mask=mid <= length, other=0)
        lo = tl.where((mid <= length) & (value <= rank), mid + 1, lo)
        stride = stride // 2
    return lo - 1 + prefix


@triton.jit(do_not_specialize=["length", "size"])
def _inverse(Mask, Positions, length, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.program_id(1)
    pos = _upper_bound(Mask, i - 1, length, row)
    tl.store(Positions + row * size + i, pos, mask=i < size)


@triton.jit(do_not_specialize=["length", "queries", "k", "size"])
def _expand(
    Values,
    Groups,
    Limits,
    Mask,
    Positions,
    Out,
    length,
    queries,
    k,
    size,
    USE_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(2)
    q = row * queries + tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    take = i < k * 4
    off = q * k + i // 4
    value = tl.load(Values + off, mask=take, other=-float("inf"))
    group = tl.load(Groups + off, mask=take, other=0).to(tl.int32)
    rank = tl.where(value == -float("inf"), -1, group * 4 + i % 4)
    count = tl.load(Limits + tl.num_programs(2) * queries + q).to(tl.int32)
    tail = (count >> 2) * 4 + i - 2048
    rank = tl.where(i < 2048, rank, tl.where(tail < count, tail, -1))
    if USE_MAP:
        # Packed boundaries may skip ranks. A visible rank can exceed the
        # physical length; use the inverse map's own extent, not length.
        if (count >= 0) & (count <= size - 1):
            pos = tl.load(
                Positions + row * size + rank + 1,
                mask=(i < 2051) & (rank >= -1) & (rank < size - 1),
                other=-1,
            )
        else:
            pos = _upper_bound(Mask, rank, length, row)
    else:
        pos = _upper_bound(Mask, rank, length, row)
    tl.store(Out + q * 2051 + i, pos, mask=i < 2051)


@triton.jit(do_not_specialize=["length"])
def _scatter_mask(Indices, Mask, length, BLOCK: tl.constexpr):
    q = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(Indices + q * 2051 + i, mask=i < 2051, other=-1)
    tl.store(Mask + q * length + idx, True, mask=(idx >= 0) & (idx < length))


@triton.jit(do_not_specialize=["width"])
def _reduce_scores(Scores, Limits, Out, width, BLOCK: tl.constexpr):
    # Each FP32 head arrives in matmul order. A masked score needs no loads.
    tile = tl.program_id(0)
    row = tl.program_id(1)
    i = tile * BLOCK + tl.arange(0, BLOCK)
    first = tl.load(Limits + row)
    last = tl.load(Limits + tl.num_programs(1) + row) >> 2
    value = tl.full((BLOCK,), 0.0, tl.float32)
    valid = (i >= first) & (i < last) & (i < width)
    if (tile * BLOCK < last) & ((tile + 1) * BLOCK > first):
        for head in tl.static_range(4):
            x = tl.load(Scores + (row * 4 + head) * width + i, mask=valid, other=0.0)
            value = value + tl.where(x < 0.0, 0.0, x)
    scaled = value * 0.08838834764831843
    tl.store(
        Out + row * width + i, tl.where(valid, scaled, -float("inf")), mask=i < width
    )


def _fold(dot, limits):
    b, n, _, w = dot.shape
    out = dot.new_empty((b, n, w))
    _reduce_scores[(triton.cdiv(w, 256), b * n)](
        dot, limits, out, w, 256, num_warps=4, enable_fp_fusion=False
    )
    return out


def _from_heads(dot, mask):
    b, n, _, _ = dot.shape
    limits = torch.empty(b * n * 2, device=dot.device, dtype=torch.int64)
    _limits[(b,)](mask, limits, mask.size(-1) - 1, n, max(2, triton.next_power_of_2(n)))
    merged = _fold(dot, limits)
    return _membership(merged, mask, limits)


def _select(scores, mask):
    batch, queries, width = scores.shape
    rows = batch * queries
    n = mask.size(-1) - 1
    device = scores.device
    limits = torch.empty(rows * 2, device=device, dtype=torch.int64)
    _limits[(batch,)](mask, limits, n, queries, max(2, triton.next_power_of_2(queries)))
    masked = torch.empty_like(scores)
    _mask_scores[(rows, triton.cdiv(width, 256))](
        scores, limits, masked, rows, width, 256
    )
    return _membership(masked, mask, limits)


def _membership(masked, mask, limits):
    batch, queries, width = masked.shape
    device = masked.device
    n = mask.size(-1) - 1
    # topk is sensitive to ties, NaNs and the number of candidates.
    k = min(512, width)
    values, groups = masked.topk(k, dim=-1)
    out = torch.empty((batch, queries, 2051), dtype=torch.int32, device=device)
    mapped = queries > 4
    positions = None
    size = 0
    if mapped:
        size = max(n, width * 4) + 5
        positions = torch.empty((batch, size), device=device, dtype=torch.int32)
        _inverse[(triton.cdiv(size, 256), batch)](mask, positions, n, size, 256)
    _expand[(queries, 9, batch)](
        values, groups, limits, mask, positions, out, n, queries, k, size, mapped, 256
    )
    return out


def _selection_mask(indices, n):
    batch, rows, _ = indices.shape
    mask = torch.zeros((batch, 1, rows, n), dtype=torch.bool, device=indices.device)
    _scatter_mask[(rows * batch, 9)](indices, mask, n, 256)
    return mask


@triton.jit(do_not_specialize=["queries", "length"])
def _slots(X, Mask, Slots, Masked, queries, length):
    t = tl.program_id(0)
    row = tl.program_id(1)
    Mask += row * (length + 1)
    pos = row * queries + t
    col = tl.arange(0, 256)
    start = tl.load(Mask + length - queries)
    here = tl.load(Mask + length - queries + 1 + t)
    prev = tl.load(Mask + length - queries + t)
    slot = tl.maximum(here - 1 - (start >> 2) * 4, 0)
    tl.store(Slots + pos, slot)
    x = tl.load(X + pos * 256 + col, mask=here > prev, other=0.0)
    tl.store(Masked + pos * 256 + col, x)


@triton.jit(do_not_specialize=["queries", "length", "slots"])
def _copy_tail(Mask, Groups, Tail, queries, length, slots):
    row = tl.program_id(1)
    Mask += row * (length + 1)
    Groups += row * slots * 256
    Tail += row * 1024
    start = tl.load(Mask + length - queries)
    end = tl.load(Mask + length)
    group = (end >> 2) - (start >> 2)
    col = tl.program_id(0) * 256 + tl.arange(0, 256)
    t = tl.load(
        Groups + group * 1024 + col, mask=(group >= 0) & (group < slots // 4), other=0.0
    )
    tl.store(Tail + col, t)


def _compress(states, mask, tail):
    n = mask.size(-1) - 1
    batch, q, _ = states.shape
    result = torch.empty((batch, 4, 256), device=states.device, dtype=states.dtype)
    blocks = triton.cdiv(q, 4) + 1
    if tail is None:
        window = torch.zeros(
            (batch, blocks * 4, 256), device=states.device, dtype=states.dtype
        )
    else:
        window = torch.nn.functional.pad(tail, (0, 0, 0, (blocks - 1) * 4))
    slots = torch.empty((batch, q), device=states.device, dtype=torch.int64)
    masked = torch.empty_like(states)
    _slots[(q, batch)](states, mask, slots, masked, q, n)
    # Keep the CUDA BF16 atomics, including their treatment of signed zero
    # and NaN payloads in adjacent halfwords.
    window.scatter_add_(1, slots[..., None].expand_as(states), masked)
    _copy_tail[(4, batch)](mask, window, result, q, n, blocks * 4)
    return window.view(batch, blocks, 4, 256)[:, :-1], result


@triton.jit(do_not_specialize=["length", "queries", "width"])
def _all_visible(
    Mask, Limits, Out, length, queries, width, ONE: tl.constexpr, BLOCK: tl.constexpr
):
    # All physical positions with at least one selected rank in their
    # searchsorted interval are visible. Match the negative-prefix convention
    # in _upper_bound, even for a batch with padding or sequence resets.
    row = tl.program_id(2)
    q = tl.program_id(0)
    first_offset = tl.load(Mask)
    Mask += row * (length + 1)
    if ONE:
        here = tl.load(Mask + length)
        prev = tl.load(Mask + length - 1)
        count = tl.where(here == prev, 0, here)
        start = tl.where(here - prev > 1, count - 1, 0) >> 2
    else:
        qi = row * queries + q
        start = tl.load(Limits + qi)
        count = tl.load(Limits + tl.num_programs(2) * queries + qi)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    pos = col - first_offset
    a = tl.load(Mask + pos, mask=(pos >= 0) & (pos <= length), other=0)
    b = tl.load(Mask + pos + 1, mask=(pos >= -1) & (pos < length), other=0)
    # A physical position can also be the boundary just outside the
    # cumulative sequence when the mask has a non-zero prefix.
    a = tl.where(pos == -1, -(1 << 60), a)
    b = tl.where(pos == length, 1 << 60, b)
    tail = (count >> 2) * 4
    low = tl.maximum(0, start * 4)
    high = tl.minimum(width * 4, tail)
    full = tl.maximum(a, low) < tl.minimum(b, high)
    extra = tl.maximum(a, tail) < tl.minimum(b, count)
    # Padding slots are -1 before searchsorted (up to 2051 total slots).
    padding = ((high - low < 2048) | (count - tail < 3)) & (a <= -1) & (b > -1)
    visible = (full | extra | padding) & (pos >= -1) & (pos <= length)
    tl.store(Out + (row * queries + q) * length + col, visible, mask=col < length)


def _unpruned(mask, queries, width):
    batch = mask.size(0)
    n = mask.size(-1) - 1
    if not 0 <= width <= 512:
        raise ValueError("The QSA budget does not cover all candidate groups")
    out = torch.empty((batch, 1, queries, n), device=mask.device, dtype=torch.bool)
    limits = None
    if queries > 1:
        limits = torch.empty(batch * queries * 2, device=mask.device, dtype=torch.int64)
        _limits[(batch,)](
            mask, limits, n, queries, max(2, triton.next_power_of_2(queries))
        )
    _all_visible[(queries, triton.cdiv(n, 256), batch)](
        mask, limits, out, n, queries, width, queries == 1, 256
    )
    return out
