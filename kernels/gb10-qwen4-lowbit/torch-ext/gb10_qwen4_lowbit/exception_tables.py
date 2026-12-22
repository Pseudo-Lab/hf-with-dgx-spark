"""Weight-only BF16 exceptions for Walsh expert tables.

The compact path spends 320 aligned eight-value records per expert.
The other path stores exact scalar overrides with a 16-bit page prefix,
then expands just the affected groups into a 2048-entry device buffer.
Prepare once, outside capture. No per-token reference computation.
"""

from dataclasses import replace

import torch

from . import lane_tables as lanes
from . import refine


def _groups(x):
    return x.reshape(len(x), -1, 4, 4, 2).transpose(2, 3).reshape(len(x), -1, 8)


def _dense(groups, shape):
    return groups.reshape(len(groups), -1, 4, 4, 2).transpose(2, 3).reshape(shape)


def _best(scores, n):
    # Finite nonnegative FP32, with an optional +inf for mandatory rows.
    # The smallest linear index wins every tie, even at the cutoff.
    i = torch.arange(scores.shape[1], device=scores.device, dtype=torch.int64)
    key = (scores.contiguous().view(torch.int32).long() << 21) - i
    return key.topk(n, dim=1, sorted=False).indices.sort(dim=1).values


def _capacity(limit):
    if type(limit) is not int or limit not in (320, 2048):
        raise ValueError("Expected 320 inline repairs or 2048 decoded page slots")
    return 4 if limit == 320 else 32


def _markers(limit, dev):
    n = _capacity(limit)
    i = torch.arange(limit, dtype=torch.int32, device=dev)
    stride = 4 if n == 4 else 16
    tag = i // stride
    word = i % stride
    word = (word & 7) | ((word & 8) << 1)
    for j in range(7):
        word |= ((tag >> j) & 1) << (4 * j + 3)
    return word


def _pages(x, y):
    # One uint16 count per page, followed by (uint16 offset, BF16 value).
    # No padding at the rank-14 price used in the CPU study.
    n, m, k = x.shape
    pages = m * k // 65536
    count = (14 * ((m + k) // 8 + 2) - 2 * pages) // 4
    i = _best((x.float() - y.float()).abs().view(n, -1), count)
    end = (
        torch.arange(1, pages + 1, device=x.device, dtype=i.dtype)
        .expand(n, -1)
        .contiguous()
        * 65536
    )
    end = torch.searchsorted(i, end)
    counts = end.diff(dim=1, prepend=end.new_zeros(n, 1)).short()
    source = x.view(torch.int16).view(n, -1).gather(1, i)
    body = torch.stack(((i & 65535).short(), source), dim=2).flatten(1)
    return torch.cat((counts, body), dim=1)


def from_pages(y, records):
    """Apply a serialized page table to unmodified decoded expert weights."""
    if not isinstance(y, torch.Tensor) or y.ndim != 3:
        raise ValueError("Expected an expert tensor")
    lanes.microscale.validate_shape(tuple(y.shape))
    n, m, k = y.shape
    refine._tensor(y, (n, m, k), torch.bfloat16, y.device, 2)
    pages = m * k // 65536
    size = 14 * ((m + k) // 8 + 2) // 2
    refine._tensor(records, (n, size), torch.int16, y.device, 2)
    counts = records[:, :pages].int()
    pairs = records[:, pages:].view(n, -1, 2)
    count = pairs.shape[1]
    if not bool(((counts >= 0).all()) & (counts.sum(1) == count).all()):
        raise ValueError("Invalid page counts")
    col = torch.arange(count, device=y.device).expand(n, -1).contiguous()
    page = torch.searchsorted(counts.cumsum(dim=1), col, right=True)
    idx = page * 65536 + (pairs[:, :, 0].long() & 65535)
    data = pairs[:, :, 1]
    if not bool(
        (idx.diff(dim=1) > 0).all()
        & (data.contiguous().view(torch.bfloat16).abs() <= 8).all()
    ):
        raise ValueError("Invalid page order or value")
    dst = y.clone()
    dst.view(torch.int16).view(n, -1).scatter_(1, idx, data)
    return dst


def _select(raw, x, y, limit):
    n = len(raw)
    codes = raw.view(n, -1)
    collision = (codes & 0x77777777) < _capacity(limit)
    records = None
    if limit == 320:
        # Sum the eight squared FP32 errors in selector order. Relocate
        # accidental markers first and repair those whole groups too.
        delta = _groups(x).float() - _groups(y).float()
        sq = delta.square()
        score = sq[:, :, 0]
        for j in range(1, 8):
            score = score + sq[:, :, j]
        select = _best(score.masked_fill(collision, float("inf")), limit)
        values = _groups(x).view(torch.int16)
        valid = torch.ones_like(select, dtype=torch.bool)
        required = collision
    else:
        records = _pages(x, y)
        dst = from_pages(y, records)
        values = _groups(dst).view(torch.int16)
        required = collision | (values != _groups(y).view(torch.int16)).any(2)
        select = _best(required.float(), limit)
        valid = required.gather(1, select)
    if bool((required.sum(1) > limit).any()):
        raise ValueError("Too many marker collisions for this expert")
    side = values.gather(1, select[:, :, None].expand(-1, -1, 8))
    side.masked_fill_(~valid[:, :, None], 0)
    updated = codes.clone()
    word = torch.where(
        valid, _markers(limit, raw.device)[None, :], codes.gather(1, select)
    )
    updated.scatter_(1, select, word)
    return updated.view_as(raw), side.view(torch.bfloat16), records


def _inputs(enc, raw):
    shape = lanes._shape(raw)
    lanes._ready(raw.device)
    if (
        not isinstance(enc, lanes.Encoder)
        or enc.bits != 3
        or not enc.walsh
        or not enc.sign128
        or enc.levels.device != raw.device
    ):
        raise ValueError("Only 31-bit Walsh groups are supported")
    if (raw < 0).any():
        raise ValueError("Unused canonical high bit must be zero")
    return shape


@torch.no_grad()
def repairs(enc, raw, x, *, limit=320):
    """Make markers, side values and optional page records from original BF16."""
    _capacity(limit)
    shape = _inputs(enc, raw)
    refine._tensor(x, shape, torch.bfloat16, raw.device, 2)
    low, high = torch.aminmax(x)
    if not bool((low >= -8) & (high <= 8)):
        raise ValueError("Expected finite Qwen4 weights")
    # Keep the transient index arrays local to a few experts.
    batches = []
    for codes, truth in zip(raw.split(4), x.split(4), strict=True):
        base = lanes.reference(codes, enc.levels, walsh=True, sign128=True)
        batches.append(_select(codes, truth, base, limit))
    return tuple(
        torch.cat(group) if group[0] is not None else None
        for group in zip(*batches, strict=True)
    )


def pack(enc, codes, side):
    """Tile marked words and append aligned BF16 side values to the same slab."""
    n, _, _ = _inputs(enc, codes)
    if not isinstance(side, torch.Tensor) or side.ndim != 3:
        raise ValueError("Expected eight BF16 weights per repair")
    limit = side.shape[1]
    bound = _capacity(limit)
    refine._tensor(side, (n, limit, 8), torch.bfloat16, codes.device, 2)
    if not bool((side.abs() <= 8).all()):
        raise ValueError("Invalid side values")
    if limit == 320:
        # A damaged marker cannot address another expert, even if the
        # device slab is changed after this check.
        flag = (codes & 0x77777777) < bound
        tag_hi = (codes >> 27) & 1
        tag_mid = (codes >> 23) & 1
        tag_lo = (codes >> 19) & 1
        if bool((flag & ((tag_hi & (tag_mid | tag_lo)) != 0)).any()):
            raise ValueError("Marker outside the reserved table")
    original = enc.pack(codes)
    data = torch.cat((original.low, side.view(torch.int32).flatten()))
    result = replace(original, low=data, exceptions=limit)
    result.validate()
    return result
