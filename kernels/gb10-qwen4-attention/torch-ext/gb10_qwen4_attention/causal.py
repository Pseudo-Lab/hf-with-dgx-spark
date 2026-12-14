"""Causal QSA for the GB10 verifier, with a private, ordered prefix.

Each grid plane is a real decode position. Its attention boundaries, length,
scales and K=8 floating-point reductions are identical to a single query's.
Only keys at or before that query contribute. Up to 2048 tokens, Qwen4's
indexer cannot discard a group. We still materialize the exact indexer state.
"""

import torch
import triton
import triton.language as tl

from . import gates, norm
from .bounded import CAPACITY
from .sdpa import _pv_core, _qk_core, _soft


@triton.jit
def _query(Q, K, L, Position, capacity: tl.constexpr):
    j = tl.program_id(2)
    n = tl.load(Position).to(tl.int32) + j + 1
    padded = ((n + 127) // 128) * 128
    if tl.program_id(0) * 16 < padded:
        _qk_core(Q + j * 4096, K, None, L + j * 16 * capacity, n, padded, capacity)


@triton.jit
def _normalize(L, P, A, B, Position, capacity: tl.constexpr):
    j = tl.program_id(1)
    t = (tl.load(Position).to(tl.int32) + j) // 128 + 1
    head = j * 16
    _soft(
        L + head * capacity,
        P + head * capacity,
        A + head,
        B + head * (capacity // 128),
        t,
    )


@triton.jit
def _value(P, V, A, B, Y, Position, capacity: tl.constexpr):
    j = tl.program_id(2)
    n = tl.load(Position).to(tl.int32) + j + 1
    head = j * 16
    _pv_core(
        P + head * capacity,
        V,
        A + head,
        B + head * (capacity // 128),
        Y + j * 4096,
        n,
        (n + 127) // 128,
        capacity,
    )


def attend(q, k, v, position):
    count = q.size(0)
    logits = torch.empty((count, 16, CAPACITY), device=q.device, dtype=torch.float32)
    prob = torch.empty_like(logits, dtype=q.dtype)
    alpha = logits.new_empty((count, 16))
    scale = logits.new_empty((count, 16, CAPACITY // 128))
    y = q.new_empty((count, 1, 16, 256))
    opt = {"num_warps": 1, "enable_fp_fusion": False}
    _query[(CAPACITY // 16, 2, count)](q, k, logits, position, CAPACITY, **opt)
    _normalize[(16, count)](logits, prob, alpha, scale, position, CAPACITY, **opt)
    _value[(16, 2, count)](prob, v, alpha, scale, y, position, CAPACITY, **opt)
    return y


@triton.jit
def _gather(X, Previous, Position, Out, Tail):
    # No padding or collisions in this private append. A fresh slot starts
    # at positive zero, just as in the original BF16 scatter_add_.
    j = tl.program_id(1)
    row = tl.program_id(0)
    start = tl.load(Position).to(tl.int32)
    pos = start + j
    t = (pos // 4) * 4 + row - start
    col = tl.arange(0, 256)
    before = tl.load(Previous + row * 256 + col)
    new = tl.load(X + t * 256 + col, mask=(t >= 0) & (t <= j), other=0.0)
    new = tl.where(new == 0.0, 0.0, new)
    w = tl.where(t < 0, before, new)
    off = (j * 4 + row) * 256 + col
    tl.store(Out + off, w)
    tl.store(Tail + off, tl.where((pos % 4) == 3, 0.0, w))


@triton.jit
def _save(Keys, Groups, Position, D: tl.constexpr):
    j = tl.program_id(0)
    pos = tl.load(Position).to(tl.int32) + j
    # At most one program writes each group. Keep a partial final group.
    col = tl.arange(0, 128)
    if ((pos % 4) == 3) | (j == D - 1):
        v = tl.load(Keys + j * 128 + col)
        tl.store(Groups + (pos // 4) * 128 + col, v)


def windows(x, previous, position):
    n = x.size(0)
    block = x.new_empty((n, 4, 256))
    tail = torch.empty_like(block)
    _gather[(4, n)](x, previous, position, block, tail, num_warps=2)
    return block, tail


def append(prefix, op, raw_query, kv, index, angles, positions):
    """Internal graph interface. The owner validates capacity before replay."""
    n = raw_query.size(0)
    if not (
        1 <= n <= 8
        and raw_query.shape == (n, 1, 8192)
        and kv.shape == (n, 1024)
        and index.shape == (n, 128)
        and positions.shape == (n,)
        and positions.dtype == torch.int64
        and all(t.shape == (n, 1, 64) for t in angles)
        and all(t.dtype == torch.bfloat16 for t in (raw_query, kv, index, *angles))
        and all(
            t.is_contiguous() and not t.is_neg() and t.device == prefix.keys.device
            for t in (raw_query, kv, index, positions, *angles)
        )
    ):
        raise ValueError("Expected contiguous GB10 queries, projections and positions")
    q, gate = raw_query.view(n, 1, 16, 512).chunk(2, -1)
    k, v = kv.view(n, 2, 2, 256).unbind(1)
    q = norm._rotary(q, op.q_norm.weight, *angles, False, serial=True)
    k = norm._rotary(k[:, None], op.k_norm.weight, *angles, False, serial=True)
    prefix.keys.index_copy_(2, positions, k.transpose(0, 1).transpose(1, 2))
    prefix.values.index_copy_(2, positions, v.transpose(0, 1)[None])

    block, tails = windows(
        torch.cat([index.view(n, 1, 128), *angles], dim=-1), prefix.tail, positions
    )
    prefix.tail.copy_(tails[-1:])
    keys, c, s = block.split((128, 64, 64), dim=-1)
    pooled = keys.float().mean(1).to(index.dtype)
    key = norm._rotary(
        pooled.view(n, 1, 1, 128),
        op.indexer.k_layernorm.weight,
        c[:, :1],
        s[:, :1],
        False,
        serial=True,
    ).view(n, 1, 128)
    _save[(n,)](key, prefix.groups, positions, n, num_warps=1)
    y = attend(q, prefix.keys, prefix.values, positions)
    return gates.attention_output(y, gate), tails, key
