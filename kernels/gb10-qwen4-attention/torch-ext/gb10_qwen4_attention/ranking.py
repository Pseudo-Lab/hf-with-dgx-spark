"""Select 512 complete groups for one to eight ordered GB10 queries.

Rank the FP32 scores without converting them to a smaller type. Ties at
the last score choose lower group IDs first, as in the pinned CUDA topk.
"""

import torch
import triton
import triton.language as tl

from . import membership


@triton.jit
def _value(Mat, j, col, width: tl.constexpr):
    acc = tl.full((width,), 0.0, tl.float32)
    for i in tl.static_range(4):
        v = tl.load(Mat + (4 * j + i) * width + col)
        acc = acc + tl.where(v < 0.0, 0.0, v)
    return acc * 0.08838834764831843


@triton.jit
def _radix(code, valid, B: tl.constexpr):
    bins: tl.constexpr = 1 << B
    idx = tl.arange(0, bins)
    live = valid
    k = 512
    for j in tl.static_range(32 // B):
        bit = 32 - B * (j + 1)
        digit = (code >> bit) & (bins - 1)
        hist = tl.histogram(digit, bins, mask=live)
        incl = tl.cumsum(hist, 0, reverse=True)
        bucket = tl.max(tl.where(incl >= k, idx, 0), 0)
        k = k - tl.sum(tl.where(idx > bucket, hist, 0), 0)
        live = live & (digit == bucket)
    return tl.max(tl.where(live, code, 0), 0)


@triton.jit
def _cut(Mat, Positions, Mask, WIDTH: tl.constexpr):
    j = tl.program_id(0)
    x = tl.arange(0, WIDTH)
    complete = (tl.load(Positions + j).to(tl.int32) + 1) // 4
    if complete <= 512:
        use = x <= complete
    else:
        v = _value(Mat, j, x, WIDTH)
        # Scores are nonnegative. Normalize signed zeros before treating
        # the bits as integers. CUDA topk orders NaNs before finite values.
        code = tl.where(v != v, 0x7FFFFFFF, v.to(tl.int32, bitcast=True) & 0x7FFFFFFF)  # noqa: PLR0124
        code = tl.where(x < complete, code, -1)
        pivot = _radix(code, x < complete, 8)
        high = code > pivot
        tie = code == pivot
        slots = 512 - tl.sum(high.to(tl.int32), 0)
        use = high | (tie & (tl.cumsum(tie.to(tl.int32), 0) <= slots)) | (x == complete)
    # Four consecutive Boolean mask entries per group. Store as one word.
    tl.store(Mask + j * WIDTH + x, tl.where(use, 0x01010101, 0))


def scores(q, keys):
    # Each query has four heads. With 8192 columns even sixteen
    # merged rows select a different FP32 reduction from one query
    # on the pinned GB10. Three queries still preserve the fold.
    limit = 3 if keys.size(1) == 8192 else 4
    source = q.float().view(-1, 4, 128)
    matrix = keys.float().view(-1, 128).T
    if source.size(0) <= limit:
        return (source.view(-1, 128) @ matrix).view(-1, 4, keys.size(1))
    return torch.cat(
        [
            (chunk.view(-1, 128) @ matrix).view(-1, 4, keys.size(1))
            for chunk in source.split(limit)
        ],
        0,
    )


def mask(dot, positions):
    m, _, width = dot.shape
    packed = dot.new_empty((m, width), dtype=torch.int32)
    _cut[(m,)](dot, positions, packed, width, num_warps=8, enable_fp_fusion=False)
    return packed.view(torch.bool)


def select(q, keys, positions):
    dot = scores(q, keys)
    selected = membership.decode(dot, positions)
    return mask(dot, positions) if selected is None else selected
