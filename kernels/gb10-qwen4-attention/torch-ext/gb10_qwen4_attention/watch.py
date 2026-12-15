"""Skip only masked finite rows with a safe dot product.

If Q, K and V are bounded by 2**32, the 256-term QK dot and a
tile of weighted values are far inside FP32 range. Retain every
outlier, Inf or NaN, even when its attention weight should be zero.
Reading future positions is always forbidden. The bit comparison
uses abs(BF16) <= 0x4f80, including both signs of zero.
"""

import triton
import triton.language as tl


@triton.jit
def _mark(K, V, Unsafe, Start, C: tl.constexpr):
    i = tl.program_id(0)
    if Start is not None:
        i += tl.load(Start).to(tl.int32)
    j = tl.arange(0, 512)
    off = (i + (j // 256) * C) * 256 + (j % 256)
    k = tl.load(K + off).to(tl.uint16, bitcast=True)
    v = tl.load(V + off).to(tl.uint16, bitcast=True)
    peak = tl.maximum(k & 32767, v & 32767)
    tl.store(Unsafe + i, tl.max(peak.to(tl.int32), 0) > 0x4F80)


@triton.jit
def _query(Q, Flags):
    i = tl.program_id(0)
    r = tl.arange(0, 4096)
    x = tl.load(Q + i * 4096 + r).to(tl.uint16, bitcast=True)
    tl.store(Flags + i, tl.max((x & 32767).to(tl.int32), 0) > 0x4F80)


@triton.jit
def _allow(
    Flags, Unsafe, Live, Read, Pos, C: tl.constexpr, D: tl.constexpr, Pair: tl.constexpr
):
    i = tl.program_id(0)
    j = tl.program_id(1) * (2 if Pair else 1)
    end = tl.load(Pos).to(tl.int32) + tl.minimum(D, j + (2 if Pair else 1))
    r = i * 512 + tl.arange(0, 512)
    unsafe = tl.load(Unsafe + r)
    on = tl.load(Live + j * C + r) | tl.load(Flags + j)
    if Pair:
        q = tl.minimum(D - 1, j + 1)
        on = on | tl.load(Live + q * C + r) | tl.load(Flags + q)
    read = (unsafe | on) & (r < end)
    tl.store(Read + tl.program_id(1) * C + r, read)


def mark(k, v, unsafe, pos, d):
    _mark[(d,)](k, v, unsafe, pos, k.size(2), num_warps=2)


def choose(q, unsafe, mask, pos, pair=True):
    d = q.size(0)
    cap = mask.size(-1)
    groups = (d + 1) // 2 if pair else d
    flags = mask.new_empty(d)
    read = mask.new_empty(groups, cap)
    _query[(d,)](q, flags, num_warps=4)
    _allow[(cap // 512, groups)](
        flags, unsafe, mask, read, pos, cap, d, pair, num_warps=2
    )
    return read
