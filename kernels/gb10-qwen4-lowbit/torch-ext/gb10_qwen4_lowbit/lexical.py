"""Reuse both BF16 PLE projections across already ordered n-gram lookups."""

import math

import torch
import triton
import triton.language as tl

from .kernels import _halves, _serial


@triton.jit
def _lexical(X, Keys, Values, Out, D: tl.constexpr, R: tl.constexpr):
    L: tl.constexpr = 16
    tile = tl.program_id(0)
    row = tile * R + tl.arange(0, R)
    if tile < 8192 // R:
        w = Keys
    else:
        w = Values
    partial = ()
    for i in tl.static_range(D):
        partial += (tl.full((R, L), 0.0, tl.float32),)
    for j in range(2048 // (L * 8)):
        k = j * (L * 8) + tl.arange(0, L * 8)
        mat = tl.load(w + (row % 8192)[:, None] * 2048 + k[None, :]).to(tl.float32)
        parts = ()
        for i in tl.static_range(D):
            x = tl.load(X + i * 2048 + k).to(tl.float32)
            v = tl.permute(tl.reshape(mat * x[None, :], (R, 8, L)), (0, 2, 1))
            parts += (_serial(v, partial[i]),)
        partial = parts
    for i in tl.static_range(D):
        v = partial[i]
        a = _halves(_halves(v, R, 8), R, 4)
        b = _halves(_halves(a, R, 2), R, 1)
        tl.store(Out + row + i * 10240, tl.reshape(b, (R,)))


def projections(x, keys, values):
    n = x.size(0)
    r = 4
    out = x.new_empty((n, 1, 10240))
    _lexical[(10240 // r,)](
        x,
        keys,
        values,
        out,
        n,
        r,
        num_warps=1,
        num_stages=1 if n >= 5 else 2,
        enable_fp_fusion=False,
    )
    return out


def forward(runner, layer, x, ids, undo):
    """Keep both token-history and dilated-convolution transitions causal."""
    if getattr(runner, "rust_ple", False):
        from .ple import window

        return window(runner, layer, x, ids, undo)
    cache = runner.private
    rows = []
    # State 2 contains prior token IDs. State 1 is independent of it and
    # contains the convolution window. Update each in its original order.
    for j, t in enumerate(ids.split(1)):
        rows.append(layer.ple_embedding(t, cache))
        if j < len(undo):
            history = cache.get_conv_state(1, 2)
            undo[j].append((history, history.clone()))
    emb = torch.cat(rows) if undo else rows[0]
    combined = projections(emb, layer.key_proj.weight, layer.value_proj.weight)
    out = []
    for j, (hidden, y) in enumerate(zip(x.split(1), combined.split(1), strict=True)):
        out.append(_condition(layer, hidden, y, cache))
        if j < len(undo):
            history = cache.get_conv_state(1, 1)
            undo[j].append((history, history.clone()))
    return x + (torch.cat(out) if undo else out[0])


def _condition(layer, hidden, y, cache):
    k, v = y.split((8192, 2048), -1)
    product = layer.norm_key(k) * layer.norm_query(hidden)
    score = product.view(1, 1, 4, 2048).sum(-1, keepdim=True) / math.sqrt(2048)
    logits = score.abs().clamp_min(1e-6).sqrt() * score.sign()
    f = (logits.sigmoid() * v.unsqueeze(-2)).flatten(-2)
    return f + layer._short_conv(layer.norm_conv(f), cache)


def independent(slots, layer, x, ids):
    # Reuse the key/value matrices, never a token or a causal filter state.
    rows = [
        layer.ple_embedding(token, slot.private)
        for slot, token in zip(slots, ids.split(1), strict=True)
    ]
    combined = projections(
        torch.cat(rows), layer.key_proj.weight, layer.value_proj.weight
    )
    result = [
        _condition(layer, h, y, slot.private)
        for h, y, slot in zip(x.split(1), combined.split(1), slots, strict=True)
    ]
    return x + torch.cat(result)
