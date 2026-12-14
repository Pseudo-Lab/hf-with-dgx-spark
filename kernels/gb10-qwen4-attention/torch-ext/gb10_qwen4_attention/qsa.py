"""Qwen4 sparse attention index selection with PyTorch tie breaking."""

import torch
import triton
import triton.language as tl


@triton.jit
def _maximum(a, b):
    return tl.maximum(a, b)


@triton.jit(do_not_specialize=["length", "queries"])
def _limits(Mask, Limits, length, queries, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    here = tl.load(Mask + length - queries + i + 1, mask=i < queries, other=0)
    prev = tl.load(Mask + length - queries + i, mask=i < queries, other=0)
    delta = here - prev
    count = tl.where(delta == 0, 0, here)
    start = tl.associative_scan(tl.where(delta > 1, count - 1, 0), 0, _maximum)
    tl.store(Limits + i, (start >> 2), mask=i < queries)
    tl.store(Limits + queries + i, count, mask=i < queries)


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
def _upper_bound(Mask, rank, length):
    # searchsorted(...,right=True), one shared search depth for every lane.
    lo = tl.full(rank.shape, 0, tl.int32)
    stride = length + 1
    while stride > 0:
        mid = lo + stride // 2
        value = tl.load(Mask + mid, mask=mid <= length, other=0)
        lo = tl.where((mid <= length) & (value <= rank), mid + 1, lo)
        stride = stride // 2
    return lo - 1 + tl.load(Mask).to(tl.int32)


@triton.jit(do_not_specialize=["length", "size"])
def _inverse(Mask, Positions, length, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = _upper_bound(Mask, i - 1, length)
    tl.store(Positions + i, pos, mask=i < size)


@triton.jit(do_not_specialize=["length", "queries", "k"])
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
    USE_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    q = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    take = i < k * 4
    off = q * k + i // 4
    value = tl.load(Values + off, mask=take, other=-float("inf"))
    group = tl.load(Groups + off, mask=take, other=0).to(tl.int32)
    rank = tl.where(value == -float("inf"), -1, group * 4 + i % 4)
    count = tl.load(Limits + queries + q).to(tl.int32)
    tail = (count >> 2) * 4 + i - 2048
    rank = tl.where(i < 2048, rank, tl.where(tail < count, tail, -1))
    if USE_MAP:
        pos = tl.load(
            Positions + rank + 1,
            mask=(i < 2051) & (rank >= -1) & (rank < length),
            other=-1,
        )
    else:
        pos = _upper_bound(Mask, rank, length)
    tl.store(Out + q * 2051 + i, pos, mask=i < 2051)


@triton.jit(do_not_specialize=["length"])
def _scatter_mask(Indices, Mask, length, BLOCK: tl.constexpr):
    q = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    idx = tl.load(Indices + q * 2051 + i, mask=i < 2051, other=-1)
    tl.store(Mask + q * length + idx, True, mask=(idx >= 0) & (idx < length))


def _select(scores, mask):
    _, queries, width = scores.shape
    n = mask.size(-1) - 1
    device = scores.device
    limits = torch.empty(queries * 2, device=device, dtype=torch.int64)
    _limits[(1,)](mask, limits, n, queries, max(2, triton.next_power_of_2(queries)))
    masked = torch.empty_like(scores)
    _mask_scores[(queries, triton.cdiv(width, 256))](
        scores, limits, masked, queries, width, 256
    )
    # topk is sensitive to ties, NaNs and the number of candidates.
    k = min(512, width)
    values, groups = masked.topk(k, dim=-1)
    out = torch.empty((1, queries, 2051), dtype=torch.int32, device=device)
    mapped = queries > 4
    positions = None
    if mapped:
        size = max(n, width * 4) + 5
        positions = torch.empty(size, device=device, dtype=torch.int32)
        _inverse[(triton.cdiv(size, 256),)](mask, positions, n, size, 256)
    _expand[(queries, 9)](
        values, groups, limits, mask, positions, out, n, queries, k, mapped, 256
    )
    return out


def _selection_mask(indices, n):
    rows = indices.size(1)
    mask = torch.zeros((1, 1, rows, n), dtype=torch.bool, device=indices.device)
    _scatter_mask[(rows, 9)](indices, mask, n, 256)
    return mask


@triton.jit(do_not_specialize=["queries", "length"])
def _slots(X, Mask, Slots, Masked, queries, length):
    t = tl.program_id(0)
    col = tl.arange(0, 256)
    start = tl.load(Mask + length - queries)
    here = tl.load(Mask + length - queries + 1 + t)
    prev = tl.load(Mask + length - queries + t)
    slot = tl.maximum(here - 1 - (start >> 2) * 4, 0)
    tl.store(Slots + t, slot)
    x = tl.load(X + t * 256 + col, mask=here > prev, other=0.0)
    tl.store(Masked + t * 256 + col, x)


@triton.jit(do_not_specialize=["queries", "length", "slots"])
def _copy_tail(Mask, Groups, Tail, queries, length, slots):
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
    q = states.size(1)
    result = torch.empty((1, 4, 256), device=states.device, dtype=states.dtype)
    blocks = triton.cdiv(q, 4) + 1
    if tail is None:
        window = torch.zeros(
            (1, blocks * 4, 256), device=states.device, dtype=states.dtype
        )
    else:
        window = torch.nn.functional.pad(tail, (0, 0, 0, (blocks - 1) * 4))
    slots = torch.empty((1, q), device=states.device, dtype=torch.int64)
    masked = torch.empty_like(states)
    _slots[(q,)](states, mask, slots, masked, q, n)
    # Keep the CUDA BF16 atomics, including their treatment of signed zero
    # and NaN payloads in adjacent halfwords.
    window.scatter_add_(1, slots[..., None].expand_as(states), masked)
    _copy_tail[(4,)](mask, window, result, q, n, blocks * 4)
    return window.view(1, blocks, 4, 256)[:, :-1], result
