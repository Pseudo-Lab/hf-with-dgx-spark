"""Local rescoring for a draft. The candidate weights already live on the target.

Gather a few full-precision or quantized rows directly from their decoding
layout. A reduced dot product is sufficient for proposals and is never
returned to the caller or substituted for a target evaluation.
"""

import triton
import triton.language as tl


@triton.jit
def _rank(
    X,
    Ids,
    W,
    Lo,
    Tags,
    Side,
    Scale,
    Bias,
    Column,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    N: tl.constexpr,
):
    t = tl.program_id(0)
    row = tl.load(Ids + t).to(tl.int32)
    i = tl.arange(0, K)
    block = row // 16 * (K // 128 * 16) + i // 128 * 16 + row % 16
    col = i % 16
    step = i // 16 % 8
    if B != 8:
        d = (tl.load(W + block * 16 + col) >> (4 * step)) & 15
    if B == 4:
        scale = tl.load(Scale + (block // 16 * 4 + step // 2) * 16 + block % 16).to(
            tl.float32
        )
        bias = tl.load(Bias + (block // 16 * 4 + step // 2) * 16 + block % 16).to(
            tl.float32
        )
        c = tl.load(Column + row // M * K + i).to(tl.float32)
        w = ((scale * d.to(tl.float32) + bias) * c).to(tl.bfloat16)
    else:
        index = (
            ((block // 16 * 2 + step // 4) * 16 + block % 16) * 64 + col * 4 + step % 4
        )
        low = tl.load(Lo + index)
        if B == 8:
            w = (low.to(tl.float32) * tl.load(Scale + block).to(tl.float32)).to(
                tl.bfloat16
            )
        else:
            tag = tl.load(Tags + block)
            off = (step // 4) * 64 + col * 4 + step % 4
            raw = tl.load(Side + (-1 - tag) * 128 + off, mask=tag < 0, other=0)
            hi = tl.where(tag < 0, raw, (tag + (d & 7)) | ((d & 8) << 4))
            w = (
                ((hi << 8) | low.to(tl.int32))
                .to(tl.uint16)
                .to(tl.bfloat16, bitcast=True)
            )
    x = tl.load(X + t // N * K + i)
    score = tl.sum(w.to(tl.float32) * x.to(tl.float32), axis=0)
    tl.store(Out + t, score)


def rescore(x, w, ids):
    _, m, k = w.shape
    out = x.new_empty(ids.shape)
    if w.bits == 4:
        ptrs = w.low, None, None, None, w.scale, w.bias, w.column
    elif w.bits == 8:
        ptrs = None, w.low, None, None, w.scale, None, None
    else:
        ptrs = w.high, w.low, w.tags, w.literals, None, None, None
    _rank[(ids.numel(),)](x, ids, *ptrs, out, m, k, w.bits, ids.size(-1), num_warps=4)
    return out


def select(runner, x, scores, k, count=128):
    ids = scores.topk(count, dim=-1, sorted=False).indices
    values = rescore(x.contiguous(), runner.model.lm_head.packed, ids)
    if k == 1:
        return ids.gather(1, values.argmax(-1, keepdim=True))
    v, i = values.topk(k, dim=-1)
    return v, ids.gather(1, i)
