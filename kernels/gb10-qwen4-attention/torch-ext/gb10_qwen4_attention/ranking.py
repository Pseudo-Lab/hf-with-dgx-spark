"""Select 512 complete groups for up to sixteen ordered GB10 queries.

Rank the FP32 scores without converting them to a smaller type. Ties at
the last score choose lower group IDs first, as in the pinned CUDA topk.
"""

import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import triton
import triton.language as tl

from . import membership, triangle
from .checks import qualified
from .runtime import supported, tensor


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


_record = ContextVar("observe_index_dots", default=None)


@contextmanager
def observe(*, prior=False):
    """Inspect dispatch during graph construction. Replay runs entirely on device."""
    calls = []
    marker = _record.set((prior, calls))
    try:
        yield calls
    finally:
        _record.reset(marker)


def _compute(f, q, k):
    d, w = q.size(0), k.size(1)
    # A second group of heads amortises each key read for wider matrices.
    pair = d % 2 == 0 and (w >= 4096 or (w == 2048 and d >= 4))
    heads, threads = (8, 128) if pair else (4, 256)
    out = q.new_empty((d, 4, w), dtype=torch.float32)
    membership._launch(
        f[f"index{heads}"], w // (threads // 4), threads, q, k, out, rows=4 * d // heads
    )
    return out


def _check(device, samples):
    f = membership._loaded(device)
    if f is None:
        return False
    # Qualify both entry points against separate single-query calls
    # once per device. Neither inputs nor reference are drawn from the model.
    q = samples(4, 1, 4, 128)
    for w in membership._DECODE:
        k = samples(1, w, 128)
        matrix = k.transpose(-1, -2).float().unsqueeze(1)
        expected = torch.cat([a[None].float() @ matrix for a in q]).view(4, 4, w)
        for d in (1, 4):
            x = _compute(f, q[:d], k)
            if not torch.equal(x.view(torch.int32), expected[:d].view(torch.int32)):
                return False
    return True


def _fast(q, k):
    if q.ndim != 4 or k.ndim != 3 or not supported(q):
        return None
    d, w = q.size(0), k.size(1)
    if not (
        (1 <= d <= 8 or d == 16)
        and w in membership._DECODE
        and tensor(q, q.device, torch.bfloat16, (d, 1, 4, 128))
        and tensor(k, q.device, torch.bfloat16, (1, w, 128))
        and q.data_ptr() % 8 == 0
        and k.data_ptr() % 8 == 0
        and not torch.are_deterministic_algorithms_enabled()
        and torch.get_float32_matmul_precision() == "highest"
        and os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") != "1"
        and triangle._version()
        and qualified("index", q.device)
    ):
        return None
    f = membership._loaded(q.device)
    return None if f is None else _compute(f, q, k)


def scores(q, keys):
    mark = _record.get()
    if mark is None or not mark[0]:
        out = _fast(q, keys)
        if out is not None:
            if mark is not None:
                mark[1].append((keys.size(1), q.size(0)))
            return out
    return _split(q, keys)


def _split(q, keys):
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
