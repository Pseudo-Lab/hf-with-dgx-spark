"""Qwen4 MoE for a small number of independently routed decode positions.

Retain the BF16 activation boundaries from the original shared and eight
selected experts, including their accumulation order and tied route indices.
The verification dimension never participates in a reduction.
"""

import torch
import triton
import triton.language as tl

from . import kernels, route, small
from .kernels import _halves, _serial


@triton.jit
def _front(X, Gate, Up, Router, Act, Y, P, D: tl.constexpr, INDEX: tl.constexpr):
    # Two output rows per warp. Gate and Up share a 512-row boundary.
    tile = tl.program_id(0)
    r = tile * 2 + tl.arange(0, 2)
    row = r % 512
    if tile < 256:
        w = Gate
    elif tile < 512:
        w = Up
    else:
        w = Router
    parts = ()
    for j in tl.static_range(D):
        parts += (tl.full((2, 32), 0.0, tl.float32),)
    for i in range(4):
        for u in tl.static_range(2):
            k = (2 * i + u) * 256 + tl.arange(0, 256)
            a = tl.load(w + row[:, None] * 2048 + k[None, :]).to(tl.float32)
            result = ()
            for j in tl.static_range(D):
                x = tl.load(X + k + j * 2048).to(tl.float32)
                vec = tl.permute(tl.reshape(a * x[None, :], (2, 8, 32)), (0, 2, 1))
                result += (_serial(vec, parts[j]),)
            parts = result
    for j in tl.static_range(D):
        a0 = _halves(_halves(parts[j], 2, 16), 2, 8)
        a1 = _halves(a0, 2, 4)
        a2 = _halves(a1, 2, 2)
        y = tl.reshape(_halves(a2, 2, 1), (2,))
        if not INDEX:  # noqa: SIM102 - Act can be a compile-time None
            if tile < 256:
                idx = y.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
                y = tl.load(Act + idx).to(tl.float32)
        if tile >= 512:
            tl.store(P + j * (128 if INDEX else 256) + row, y)
        else:
            tl.store(Y + j * 1024 + r, y)


@triton.jit
def _down(X, W, Y, D: tl.constexpr, R: tl.constexpr):
    # Each of 32 lanes accumulates 16 adjacent columns in FP32, then
    # combines lane halves at distances 16, 8, 4, 2 and 1. Independent
    # positions share the weight load without changing this order.
    r = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, 512)
    weights = tl.load(W + r[:, None] * 512 + col[None, :]).to(tl.float32)
    for i in tl.static_range(D):
        x = tl.load(X + i * 512 + col).to(tl.float32)
        v = weights * x[None, :]
        split = tl.permute(tl.reshape(v, (R, 32, 2, 8)), (0, 1, 3, 2))
        first, second = tl.split(split)
        left = _serial(first, tl.full((R, 32), 0.0, tl.float32))
        values = _serial(second, left)
        a = _halves(_halves(values, R, 16), R, 8)
        b = _halves(_halves(a, R, 4), R, 2)
        y = tl.reshape(_halves(b, R, 1), (R,))
        tl.store(Y + i * 2048 + r, y)


def down(x, w):
    d = x.size(0)
    r, warps = 2, 1
    out = x.new_empty((d, 2048))
    _down[(2048 // r,)](
        x, w, out, d, r, num_warps=warps, num_stages=1, enable_fp_fusion=False
    )
    return out


@triton.jit
def _activate(Z, Silu, Y):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    gate_pos = (i // 512) * 1024 + i % 512
    code = tl.load(Z + gate_pos).to(tl.uint16, bitcast=True).to(tl.int32)
    silu = tl.load(Silu + code).to(tl.float32)
    up = tl.load(Z + gate_pos + 512).to(tl.float32)
    tl.store(Y + i, silu * up)


@triton.jit
def _term(Y, G, i: tl.constexpr, col):
    y = tl.load(Y + i * 2048 + col).to(tl.float32)
    g = tl.load(G + i).to(tl.float32)
    return (y * g).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _combine(Y, G, Shared, Weight, Table, Out):
    batch = tl.program_id(1)
    col = tl.program_id(0) * 128 + tl.arange(0, 128)
    y = Y + batch * 8 * 2048
    gates = G + batch * 8
    a = _term(y, gates, 0, col) + _term(y, gates, 4, col)
    b = _term(y, gates, 1, col) + _term(y, gates, 5, col)
    c = _term(y, gates, 2, col) + _term(y, gates, 6, col)
    d = _term(y, gates, 3, col) + _term(y, gates, 7, col)
    # ATen starts the reduction at positive zero. Do not reassociate.
    v = ((a + b) + c) + d
    v = tl.where(v == 0.0, 0.0, v)
    w = tl.load(Weight + batch).to(tl.uint16, bitcast=True).to(tl.int32)
    prob = tl.load(Table + w).to(tl.float32)
    pos = col + batch * 2048
    shared = tl.load(Shared + pos).to(tl.float32)
    final = v.to(tl.bfloat16).to(tl.float32) + (prob * shared).to(tl.bfloat16).to(
        tl.float32
    )
    tl.store(Out + pos, final)


def front(x, shared, router, silu):
    n = x.size(0)
    mid = x.new_empty((n, 1024))
    logits = x.new_empty((n, 256))
    _front[(640,)](
        x,
        shared.gate_proj.weight,
        shared.up_proj.weight,
        router.weight,
        silu,
        mid,
        logits,
        n,
        False,
        num_warps=1,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return mid[:, :512] * mid[:, 512:], logits


def projections(op, x):
    # At most 512 groups are visible, so no query ranking is needed.
    # The final 128 rows are the index key, retained for cache equivalence.
    n = x.size(0)
    kv = x.new_empty((n, 1024))
    ix = x.new_empty((n, 128))
    _front[(576,)](
        x,
        op.k_proj.weight,
        op.v_proj.weight,
        op.indexer.index_qk_proj.weight[512:],
        None,
        kv,
        ix,
        n,
        True,
        num_warps=1,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return kv, ix


def block(op, x, tables):
    n = x.size(0)
    flat = x.view(n, 2048)
    silu, sigmoid, _ = tables
    shared, logits = front(flat, op.shared_expert, op.gate, silu)
    values = down(shared, op.shared_expert.down_proj.weight)
    weights = small.shared(flat, op.shared_expert_gate.weight)
    gates, labels = route.select(
        torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
    )
    mapped = kernels.fragments.coalesce(labels) if n > 1 else None

    def project(value, w):
        fmt = kernels.loss_frag if w.bits == 12 else kernels.fragments
        return fmt.project(value, w, labels, mapped=mapped)

    z = project(flat, op.experts.up)
    mid = x.new_empty((n * 8, 512))
    _activate[(n * 32,)](z, silu, mid, num_warps=1)
    experts = project(mid, op.experts.down)
    output = torch.empty_like(x)
    _combine[(16, n)](
        experts,
        gates,
        values,
        weights,
        sigmoid,
        output,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return output
