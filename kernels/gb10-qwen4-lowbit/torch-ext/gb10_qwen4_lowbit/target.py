"""Evaluate each candidate at its true position, including causal state.

A block is a single sequence. Only independent projections and expert work
run across positions. No query sees a future key. Each possible committed
prefix has a rollback graph that restores its exact live state.
"""

import torch

from . import hyper, lexical, moe, pairs, small
from .checks import _CAPTURING
from .qkv import Projection, joint


def _residual(att, op, x, tables):
    normalized = torch.empty_like(x)
    att.norm._rms[(4 * x.size(0),)](
        x,
        op.hc_norm.weight,
        normalized,
        2048,
        128,
        1,
        2048,
        2048,
        4,
        num_warps=4,
        enable_fp_fusion=False,
    )
    inner = hyper.block(normalized, op.input_mix_weight_down.packed, act=tables[0])
    gate = hyper.block(inner, op.input_mix_weight_up.packed)
    inject = (
        None
        if op.block_inject_weight is None
        else small.inj(normalized, op.block_inject_weight.weight)
    )
    return att.gates._combine(normalized, gate, inject, tables)


def _linear(op, x, binding=None):
    return pairs.project(binding, x, op.packed)


def _indexed(runner, op, i, y, positions, undo):
    prefix = runner.prefixes[i]
    angles, offsets, groups = positions
    query = _linear(op.q_proj, y, runner.front)
    kv, index = moe.projections(op, y, runner.capacity > 2048, runner.gate_kv)
    z, tails, key = runner.attention.causal.append(
        prefix, op, query, kv, index, angles, offsets
    )
    for j, changes in enumerate(undo):
        # On a partial commit only the last live group can be wrong.
        # Future groups are invisible and always overwritten before use.
        changes.extend(
            [
                (prefix.groups, key[j : j + 1], groups[j : j + 1]),
                (prefix.tail, tails[j : j + 1]),
            ]
        )
    return _linear(op.o_proj, z, runner.front)


def _recurrent(runner, op, i, y, undo, pending):
    cache = runner.private
    history = cache.get_conv_state(i)
    initial = cache.get_recurrent_state(i)
    if type(op.in_proj_z.packed) is Projection:
        qkv, z = joint(y, op.in_proj_qkv.packed, op.in_proj_z.packed)
    else:
        qkv = _linear(op.in_proj_qkv, y, runner.front)
        z = _linear(op.in_proj_z, y, runner.front)
    ab = small.coefficients(op, y)
    defer = y.size(0) >= 3
    result = runner.attention.window.advance(
        qkv,
        ab,
        op.conv1d.weight,
        history,
        initial,
        runner.coeff[i],
        runner.tables,
        defer=defer,
    )
    if defer:
        values, copies, records = result
        pending.append((initial, records))
        for changes, copy in zip(undo, copies, strict=True):
            changes.append((history, copy.view_as(history)))
    else:
        values, copies = result
        for changes, (old_history, state) in zip(undo, copies, strict=True):
            changes.extend([(history, old_history), (initial, state)])
    cache.layers[i].cumulative_length_linear.add_(y.size(0))
    normalized = op.norm(values.view(-1, 128), z.view(-1, 128))
    return _linear(op.out_proj, normalized.view(y.size(0), 1, 4096), runner.front)


def forward(runner, ids, taps=()):
    """Capture only. ids is private, contiguous, and checked by the caller."""
    n = ids.size(0)
    undo = [[] for _ in range(n - 1)]
    pending = []
    x = runner.text.embed_tokens(ids)
    offsets = (
        runner.position
        if n == 1
        else runner.position + torch.arange(n, device=ids.device)
    )
    pieces = [
        runner.text.rotary_emb(x[j : j + 1], pos.view(1, 1, 1))
        for j, pos in enumerate(offsets.split(1))
    ]
    angles = (
        pieces[0] if n == 1 else tuple(torch.cat(v) for v in zip(*pieces, strict=True))
    )
    positions = angles, offsets, offsets >> 2
    x = x.repeat(1, 1, 4)
    features = []
    att = runner.attention
    for i, layer in enumerate(runner.text.layers):
        if i == 1:
            x = lexical.forward(runner, layer.ple, x, ids, undo)
        y, f = _residual(att, layer.attn_hyper_connection, x, runner.tables)
        if i in taps:
            features.append(y)
        if i in runner.prefixes:
            z = _indexed(runner, layer.self_attn, i, y, positions, undo)
        else:
            z = _recurrent(runner, layer.linear_attn, i, y, undo, pending)
        x = small.join(x, z, f)
        y, f = _residual(att, layer.mlp_hyper_connection, x, runner.tables)
        z = moe.block(
            layer.mlp,
            y,
            runner.tables,
            runner.gate_kv,
            binding=runner.front if n == 16 else None,
        )
        x = small.join(x, z, f)
    top, _ = _residual(att, runner.text.hyper_connection_mixer, x, runner.tables)
    # The optional greedy head runs after replay. Logit requests must
    # instead get the complete, ordered output projection.
    logits = (
        top
        if runner.head is not None
        else _linear(runner.model.lm_head, top, runner.front)
    )
    runner.position.add_(n)
    return logits, torch.cat(features, dim=-1) if features else x, undo, pending


def _commit(runner, snapshots, pending, width, take):
    for state, records in pending:
        runner.attention.window.commit(state, records, take)
    if take == width:
        return
    n = width - take
    undo = snapshots[take - 1]
    for dst, recorded, *indices in undo:
        if indices:
            dst.index_copy_(1, indices[0], recorded)
        else:
            dst.copy_(recorded)
    for i in runner.coeff:
        runner.private.layers[i].cumulative_length_linear.sub_(n)
    runner.position.sub_(n)


class Block:
    def __init__(self, runner, width, taps):
        if not (
            2 <= width <= 8
            or (width == 16 and runner.capacity == 2048 and runner.front is not None)
        ):
            raise ValueError("Use 2..8 positions or the 16-position GB10 suffix path")
        self.runner = runner
        self.width = width
        self.tokens = torch.ones((width, 1), device=runner.device, dtype=torch.long)
        self.graph = torch.cuda.CUDAGraph()
        self.back = {i: torch.cuda.CUDAGraph() for i in range(1, width + (width >= 3))}
        stream = torch.cuda.Stream(device=runner.device)
        stream.wait_stream(runner.stream)
        with torch.cuda.stream(stream):
            for _ in range(2):
                _, _, snapshots, pending = forward(runner, self.tokens, taps)
                _commit(runner, snapshots, pending, width, 1)
            del snapshots, pending
        runner.stream.wait_stream(stream)
        mark = _CAPTURING.set(True)
        try:
            with torch.cuda.graph(self.graph, stream=stream):
                self.logits, self.features, self.snapshots, self.pending = forward(
                    runner, self.tokens, taps
                )
            # Keep all undo buffers live. A failed prediction is never repaired
            # by rereading a rounded state or by rerunning the target model.
            for i, rollback in self.back.items():
                with torch.cuda.graph(rollback, stream=stream):
                    _commit(runner, self.snapshots, self.pending, width, i)
        finally:
            _CAPTURING.reset(mark)

    def verify(self, current, proposal):
        self.tokens[:1].copy_(current)
        self.tokens[1:].copy_(proposal)
        self.graph.replay()
        return self.runner._score(self.logits)

    def commit(self, runner, n):
        if n in self.back:
            self.back[n].replay()
        runner.length += n
