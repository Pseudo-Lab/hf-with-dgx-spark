"""Evaluate each candidate at its true position, including causal state.

A block is a single sequence. Only independent projections and expert work
run across positions. No query sees a future key. Each possible committed
prefix can restore its exact live state via a graph or a linked commit.
"""

import torch

from . import (
    byteproj,
    dual,
    hc_tail,
    hyper,
    lexical,
    moe,
    narrow_int8,
    pairs,
    signed,
    small,
)
from .checks import _CAPTURING
from .qkv import Projection, joint


def _capture_passes(block):
    """Include the capture itself when auditing every QSA invocation."""
    from . import front

    return 2 if front._FAST_PREFLIGHT.get() and block._direct else 3


def _mixed_residual(runner, op, parts):
    sizes = [v.size(0) for v in parts]
    y, f = _residual(
        runner.attention,
        op,
        torch.cat(parts),
        runner.tables,
        mixer_binding=runner.front,
    )
    return y.split(sizes), None if f is None else f.split(sizes)


def _normalize(att, op, x):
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
    return normalized


def _residual(att, op, x, tables, *, mixer_binding=None):
    return _after_norm(att, op, _normalize(att, op, x), tables, mixer_binding)


def _mixed_normalized(runner, op, normalized):
    y, f = _after_norm(runner.attention, op, normalized, runner.tables, runner.front)
    return y.split(8), None if f is None else f.split(8)


def _after_norm(att, op, normalized, tables, mixer_binding):
    if mixer_binding is None:
        inner = hyper.block(normalized, op.input_mix_weight_down.packed, act=tables[0])
        gate = hyper.block(inner, op.input_mix_weight_up.packed)
    else:
        from . import mixer

        gate = mixer.project(mixer_binding, normalized, op, tables[0])
    inject = (
        None
        if op.block_inject_weight is None
        else small.inj(normalized, op.block_inject_weight.weight)
    )
    return att.gates._combine(normalized, gate, inject, tables)


def _linear(op, x, binding=None):
    return pairs.project(binding, x, op.packed)


def _attention(runner, op, x):
    if getattr(runner, "narrow_int8", False) and narrow_int8.supports(x):
        return narrow_int8.project(runner.front, x, runner.signed[op.packed])
    if getattr(runner, "rust_dual_attn", False) and dual.supports(x):
        return dual.project(runner.front, x, runner.signed.pair(op.packed))
    if runner.rust_byte_attn and byteproj.supports(x):
        return byteproj.project(runner.front, x, op.packed)
    if runner.rust_int8 and signed.supports(x):
        return signed.project(runner.front, x, runner.signed[op.packed])
    return _linear(op, x, runner.front)


def _indexed(
    runner, op, i, y, positions, undo, *, projected=None, unprojected=False, stem=0
):
    prefix = runner.prefixes[i]
    angles, offsets, groups = positions
    if projected is not None:
        query = projected[0]
    elif getattr(runner, "narrow_int8", False) and narrow_int8.supports(y):
        query = narrow_int8.project(
            runner.front, y, runner.signed.query(op.q_proj.packed)
        )
    elif getattr(runner, "rust_dual_attn", False) and dual.supports(y):
        query = dual.project(runner.front, y, runner.signed.pair(op.q_proj.packed))
    else:
        query = _linear(op.q_proj, y, runner.front)
    kv, index = moe.projections(op, y, runner.capacity > 2048, runner.gate_kv)
    if stem:
        from . import leaves

        z = leaves.indexed(runner, prefix, op, query, kv, index, positions, undo, stem)
        return _attention(runner, op.o_proj, z)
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
    return z if unprojected else _attention(runner, op.o_proj, z)


def _recurrent(
    runner,
    op,
    i,
    y,
    undo,
    pending,
    *,
    initial=None,
    projected=None,
    unprojected=False,
    buffer=None,
    carry=False,
    stem=0,
):
    cache = runner.private
    history = cache.get_conv_state(i)
    if initial is None:
        initial = cache.get_recurrent_state(i)
    if projected is not None:
        qkv, z = projected
    elif getattr(runner, "narrow_int8", False) and narrow_int8.supports(y):
        qkv, z = narrow_int8.project(
            runner.front,
            y,
            runner.signed[op.in_proj_qkv.packed],
            runner.signed[op.in_proj_z.packed],
        )
    elif getattr(runner, "rust_dual_attn", False) and dual.supports(y):
        qkv, z = dual.project(
            runner.front,
            y,
            runner.signed.pair(op.in_proj_qkv.packed),
            runner.signed.pair(op.in_proj_z.packed),
        )
    elif runner.rust_byte_attn and byteproj.supports(y):
        qkv, z = byteproj.project(
            runner.front, y, op.in_proj_qkv.packed, op.in_proj_z.packed
        )
    elif runner.rust_int8 and signed.supports(y):
        qkv, z = signed.project(
            runner.front,
            y,
            runner.signed[op.in_proj_qkv.packed],
            runner.signed[op.in_proj_z.packed],
        )
    elif type(op.in_proj_z.packed) is Projection:
        qkv, z = joint(y, op.in_proj_qkv.packed, op.in_proj_z.packed)
    else:
        qkv = _linear(op.in_proj_qkv, y, runner.front)
        z = _linear(op.in_proj_z, y, runner.front)
    ab = (
        runner.delta[op].project(y)
        if runner.delta is not None
        else small.coefficients(op, y)
    )
    if buffer is None:
        buffer = getattr(runner, "_window_buffer", None)
    defer = y.size(0) >= 3 or buffer is not None
    result = runner.attention.window.advance(
        qkv,
        ab,
        op.conv1d.weight,
        history,
        initial,
        runner.coeff[i],
        runner.tables,
        defer=defer,
        **({"_stem": stem} if stem else {}),
        **({"_carry": True} if carry else {}),
        **({"_buffer": buffer} if buffer is not None else {}),
    )
    if carry:
        *result, following = result
    if defer:
        values, copies, records = result
        if records is not None:
            pending.append((initial, records))
        for changes, copy in zip(undo, copies, strict=True):
            changes.append((history, copy.view_as(history)))
    else:
        values, copies = result
        for changes, (old_history, state) in zip(undo, copies, strict=True):
            changes.extend([(history, old_history), (initial, state)])
    cache.layers[i].cumulative_length_linear.add_(y.size(0))
    normalized = op.norm(values.view(-1, 128), z.view(-1, 128))
    rows = normalized.view(y.size(0), 1, 4096)
    output = rows if unprojected else _attention(runner, op.out_proj, rows)
    return (output, following) if carry else output


def _from_joined(runner, op, normalized):
    if normalized.size(0) in (256, 512, 1024):
        groups = [_from_joined(runner, op, x) for x in normalized.split(128)]
        return tuple(t for ys, _ in groups for t in ys), None if groups[0][
            1
        ] is None else tuple(t for _, fs in groups for t in fs)
    y, f = _after_norm(runner.attention, op, normalized, runner.tables, runner.front)
    return y.split(16), None if f is None else f.split(16)


def _linked_inputs(
    runner,
    layer,
    i,
    xs,
    tokens,
    slabs,
    attn_tile,
    *,
    rust_mixer=False,
    prepared=None,
    early=None,
):
    """Advance PLE in order, then optionally share attention input weights.

    The projections are row-local. Query/conv state is consumed later, in
    the same order as the 16-row case. Neither cache sees a future row.
    """
    from . import front
    from .qkv import panel_parts

    if len(xs) in (16, 32, 64):
        for start in range(0, len(xs), 8):
            yield from _linked_inputs(
                runner,
                layer,
                i,
                xs[start : start + 8],
                tokens[start : start + 8],
                slabs[start : start + 8],
                attn_tile,
                rust_mixer=rust_mixer,
                early=early,
                prepared=None
                if prepared is None
                else prepared[start * 16 : start * 16 + 128],
            )
        return
    span = attn_tile // 16
    if (
        span == 2
        and len(xs) == 8
        and (
            front._LINKED_LAYOUT.get()
            if getattr(runner, "rust_int8", False)
            else front._LINKED_BF16.get()
        )
    ):
        span = 8
    indexed = i in runner.prefixes
    if rust_mixer:
        if i == 1:
            # Lexical history is causal. Only project after all snapshots exist.
            xs = [
                lexical.forward(runner, layer.ple, x, token, slab, early=early)
                for x, token, slab in zip(xs, tokens, slabs, strict=True)
            ]
        if prepared is None:
            ys, fs = _mixed_residual(runner, layer.attn_hyper_connection, xs)
        else:
            ys, fs = _from_joined(runner, layer.attn_hyper_connection, prepared)
    for start in range(0, len(xs), span):
        ready = []
        for p in range(start, start + span):
            x = xs[p]
            if rust_mixer:
                ready.append((x, ys[p], fs[p]))
                continue
            if i == 1:
                x = lexical.forward(
                    runner, layer.ple, x, tokens[p], slabs[p], early=early
                )
            y, f = _residual(
                runner.attention, layer.attn_hyper_connection, x, runner.tables
            )
            ready.append((x, y, f))
        if span == 1:
            yield (*ready[0], None)
        else:
            op = layer.self_attn if indexed else layer.linear_attn
            values = [y for _, y, _ in ready]
            if getattr(runner, "rust_int8", False) and not (
                span == 8 and front._PREPARED_INT8.get()
            ):
                from . import int8_panel

                projected = int8_panel.inputs(runner.front, op, values, indexed)
            elif span == 8:
                from . import bf16_panel

                projected = bf16_panel.inputs(
                    runner.front,
                    op,
                    values,
                    indexed,
                    prepared=getattr(runner, "_bf16_panels", None),
                )
            else:
                projected = panel_parts(op, values, indexed)
            for state, proj in zip(ready, projected, strict=True):
                yield (*state, proj)


def _linked_outputs(runner, layer, i, waiting):
    from . import bf16_panel, front, int8_panel

    xs, rows, fs = zip(*waiting, strict=True)
    op = layer.self_attn.o_proj if i in runner.prefixes else layer.linear_attn.out_proj
    if runner.rust_int8 and not (len(rows) == 8 and front._PREPARED_INT8.get()):
        ys = int8_panel.outputs(runner.front, op, rows)
    else:
        ys = bf16_panel.outputs(
            runner.front, op, rows, prepared=getattr(runner, "_bf16_panels", None)
        )
    return zip(xs, ys, fs, strict=True)


def _linked(
    runner,
    ids,
    embedded,
    positions,
    undo,
    pending,
    *,
    expert_tile,
    attn_tile=16,
    rust_mixer=False,
    early=None,
):
    """One causal graph with two to 64 consecutive 16-position tiles.

    Routed experts and input projections can share weights across
    tiles. Each tile sees the exact
    FP32 state at its start. The private starting state remains untouched
    until the target accepts a prefix.
    """
    n = ids.size(0)
    tiles = range(0, n, 16)
    tokens = ids.split(16)
    angles, offsets, groups = positions
    parts = [
        (tuple(v[t : t + 16] for v in angles), offsets[t : t + 16], groups[t : t + 16])
        for t in tiles
    ]
    # A tile preceding another needs a snapshot of its last position.
    slabs = [undo[t : t + 16] for t in tiles]
    xs = list(embedded.repeat(1, 1, 4).split(16))
    att, tables = runner.attention, runner.tables
    from . import front, row_norm

    fuse = front._LINKED_ROWS.get() == "fused"
    prepared = None
    copy_state = front._LINKED_STATE.get()
    bf16 = (
        n in (128, 256, 512, 1024) and front._LINKED_BF16.get() and not runner.rust_int8
    )
    packed_panel = attn_tile == 32 and (runner.rust_int8 or bf16)
    group = (
        8 if bf16 or (n in (128, 256, 512, 1024) and front._LINKED_LAYOUT.get()) else 2
    )
    for i, layer in enumerate(runner.text.layers):
        waiting = []
        feed, rest = [], []
        middle = None
        updates = []
        joined = []
        rows = _linked_inputs(
            runner,
            layer,
            i,
            xs,
            tokens,
            slabs,
            attn_tile,
            rust_mixer=rust_mixer,
            prepared=prepared,
            early=early,
        )
        for p, (x, y, f, projected) in enumerate(rows):
            if i in runner.prefixes:
                z = _indexed(
                    runner,
                    layer.self_attn,
                    i,
                    y,
                    parts[p],
                    slabs[p],
                    projected=projected,
                    unprojected=packed_panel,
                )
            else:
                carry = copy_state and p + 1 < len(tiles)
                z = _recurrent(
                    runner,
                    layer.linear_attn,
                    i,
                    y,
                    slabs[p][:15],
                    updates,
                    initial=middle,
                    carry=carry,
                    projected=projected,
                    unprojected=packed_panel,
                )
                if p + 1 < len(tiles):
                    history = runner.private.get_conv_state(i)
                    slabs[p][15].append((history, history.clone()))
                    if carry:
                        z, middle = z
                        front._hit("carry16")
                    else:
                        start, records = updates[-1]
                        middle = start.clone()
                        att.window.commit(middle, records, 16)
                else:
                    pending.append(tuple(v for pair in updates for v in pair))
            if packed_panel:
                # Project outputs after advancing the final stripe in this group.
                # Both QSA and DeltaNet remain strictly causal. Projections
                # are row-local and touch neither the live cache nor undo.
                waiting.append((x, z, f))
                if len(waiting) < group:
                    continue
                pairs_out = _linked_outputs(runner, layer, i, waiting)
                waiting = []
            else:
                pairs_out = ((x, z, f),)
            for x, z, f in pairs_out:
                if fuse:
                    joined.append((x, z, f))
                    continue
                x = small.join(x, z, f)
                if rust_mixer:
                    joined.append(x)
                else:
                    y, f = _residual(att, layer.mlp_hyper_connection, x, tables)
                    feed.append(y)
                    rest.append((x, f))
        if waiting:
            raise RuntimeError("Unpaired linked attention output")
        if fuse:
            mix = layer.mlp_hyper_connection
            residual, norm = row_norm.project(
                runner.front, mix, *zip(*joined, strict=True), tile=16
            )
            front._hit("linked_norm")
            feed, weights = _from_joined(runner, mix, norm)
            rest = list(zip(residual, weights, strict=True))
        elif rust_mixer:
            feed, weights = _mixed_residual(runner, layer.mlp_hyper_connection, joined)
            rest = list(zip(joined, weights, strict=True))
        pair = moe.many(
            layer.mlp,
            feed,
            tuple(slice(j, j + 1) for j in range(len(tiles))),
            tables,
            runner.front,
            runner.gate_kv,
            expert_tile=expert_tile,
            compact_jobs=n >= 256
            or (front._LINKED_EXPERTS.get() is not None and n > 32),
            linked_shared=front._LINKED_SHARED.get(),
        )
        if fuse and i != 0:
            # PLE modifies the first MLP output before the next RMSNorm.
            # All later norms consume this exact residual, including the final mixer.
            upcoming = (
                runner.text.layers[i + 1].attn_hyper_connection
                if i + 1 < len(runner.text.layers)
                else runner.text.hyper_connection_mixer
            )
            left, coeff = zip(*rest, strict=True)
            xs, prepared = row_norm.project(
                runner.front, upcoming, left, pair, coeff, tile=16
            )
            front._hit("linked_norm")
        else:
            xs = [small.join(x, y, f) for (x, f), y in zip(rest, pair, strict=True)]
    scores = []
    op = runner.text.hyper_connection_mixer
    if fuse:
        features, _ = _from_joined(runner, op, prepared)
    elif rust_mixer:
        features, _ = _mixed_residual(runner, op, xs)
    else:
        features = (_residual(att, op, x, tables)[0] for x in xs)
    if front._LINKED_VOCAB.get():
        # Share independent vocabulary projections within 128 rows.
        # Keep their original storage for the one-panel case.
        chunks = list(features)
        wide = n in (128, 256, 512, 1024) and front._LINKED_VOCAB128.get()
        cache = None
        if wide and front._PREPARED_VOCAB.get():
            cache = runner._vocab_panel
        results = []
        for j in range(0, len(chunks), 8):
            parts = chunks[j : j + 8]
            if cache is not None:
                result = cache.project(
                    runner.front, runner.model.lm_head, torch.cat(parts)
                )
            else:
                result = pairs.vocabulary(
                    runner.front, runner.model.lm_head, parts, interleaved=wide
                )
            results.append(result)
        output = results[0] if len(results) == 1 else torch.cat(results)
    else:
        for top in features:
            if runner.head is None:
                top = _linear(runner.model.lm_head, top, runner.front)
            scores.append(top)
        output = torch.cat(scores)
    runner.position.add_(n)
    return output, torch.cat(xs), undo, pending


def _settle(window, update, take):
    # Each pair is the exact initial state and 16 transitions for that
    # tile. Read a snapshot, never replay the accepted earlier tiles.
    tile, offset = divmod(take - 1, 16)
    if tile:
        update[0].copy_(update[2 * tile])
    window.commit(update[0], update[2 * tile + 1], offset + 1)


def forward(
    runner,
    ids,
    taps=(),
    *,
    expert_tile=8,
    attn_tile=16,
    rust_mixer=False,
    stem=0,
    defer_leaf=False,
    joint_leaf=False,
):
    """Capture only. ids is private, contiguous, and checked by the caller."""
    n = ids.size(0)
    undo = [[] for _ in range(n - 1)]
    pending = []
    from . import early_grams

    early = early_grams.begin(runner, ids, stem, joint_leaf=joint_leaf)
    x = runner.text.embed_tokens(ids)
    offsets = (
        runner.position
        if n == 1
        else runner.position + torch.arange(n, device=ids.device)
    )
    if stem:
        from . import leaves

        # Both possible final tokens occupy the very same logical position.
        offsets[-1:].copy_(offsets[-2:-1])
    from . import front

    if n in (32, 64, 128, 256, 512, 1024) and front._LINKED_ROWS.get() is not None:
        # Treat each token as a separate text-only batch of length one.
        # This matches the old [1,1,1] position for every row independently.
        front._hit("linked_positions")
        angles = runner.text.rotary_emb(x, offsets.view(1, n, 1))
    else:
        pieces = [
            runner.text.rotary_emb(x[j : j + 1], pos.view(1, 1, 1))
            for j, pos in enumerate(offsets.split(1))
        ]
        angles = (
            pieces[0]
            if n == 1
            else tuple(torch.cat(v) for v in zip(*pieces, strict=True))
        )
    positions = angles, offsets, offsets >> 2
    if n in (32, 64, 128, 256, 512, 1024):
        if taps:
            raise ValueError("Linked blocks are for MTP only")
        result = _linked(
            runner,
            ids,
            x,
            positions,
            undo,
            pending,
            early=early,
            expert_tile=expert_tile,
            attn_tile=attn_tile,
            rust_mixer=rust_mixer,
        )
        if early is not None:
            early.finish()
        return result
    x = x.repeat(1, 1, 4)
    # Each row remains independent, including a partial last warp tile.
    mix = runner.front if runner.rust_short_mixer else None
    policy = getattr(runner, "short_residual", None) if n <= 8 else None
    fused = policy in ("norm", "both")
    prepared = None
    layers = runner.text.layers

    def residual(op, x, normalized):
        if normalized is None:
            normalized = _normalize(att, op, x)
        if policy in ("mixer", "both"):
            return hc_tail.project(runner.front, op, normalized, runner.tables)
        return _after_norm(att, op, normalized, runner.tables, mix)

    features = []
    att = runner.attention
    for i, layer in enumerate(runner.text.layers):
        if i == 1:
            x = (
                leaves.lexical_pair(runner, layer.ple, x, ids, undo, stem, early=early)
                if stem
                else lexical.forward(runner, layer.ple, x, ids, undo, early=early)
            )
        y, f = residual(layer.attn_hyper_connection, x, prepared)
        prepared = None
        if i in taps:
            features.append(y)
        if i in runner.prefixes:
            z = _indexed(runner, layer.self_attn, i, y, positions, undo, stem=stem)
        else:
            z = _recurrent(
                runner,
                layer.linear_attn,
                i,
                y,
                undo,
                pending,
                buffer=getattr(runner, "_flex", None)
                if n > 1 and (not stem or defer_leaf)
                else None,
                stem=stem,
            )
        if fused:
            x, prepared = hc_tail.join(
                runner.front, layer.mlp_hyper_connection, x, z, f
            )
        else:
            x = small.join(x, z, f)
        y, f = residual(layer.mlp_hyper_connection, x, prepared)
        prepared = None
        z = moe.block(
            layer.mlp,
            y,
            runner.tables,
            runner.gate_kv,
            # Short grouped panels also need the decoder's launch binding.
            binding=runner.front
            if n == 16
            or moe._vector_pair(layer.mlp, n)
            or getattr(layer.mlp.experts.up, "panel", False)
            else None,
        )
        # Between blocks 0 and 1 PLE modifies x before normalization.
        if fused and i:
            following = (
                layers[i + 1].attn_hyper_connection
                if i + 1 < len(layers)
                else runner.text.hyper_connection_mixer
            )
            x, prepared = hc_tail.join(runner.front, following, x, z, f)
        else:
            x = small.join(x, z, f)
    final = runner.text.hyper_connection_mixer
    top, _ = _after_norm(
        att,
        final,
        _normalize(att, final, x) if prepared is None else prepared,
        runner.tables,
        mix,
    )
    # The optional greedy head runs after replay. Logit requests must
    # instead get the complete, ordered output projection.
    logits = (
        top
        if runner.head is not None
        else _linear(runner.model.lm_head, top, runner.front)
    )
    if early is not None:
        early.finish()
    runner.position.add_(n)
    return logits, torch.cat(features, dim=-1) if features else x, undo, pending


def _commit(runner, snapshots, pending, width, take, *, stem=0):
    for update in pending:
        if stem and take > stem:
            runner.attention.window.commit(*update, stem + 1, _last=take - 1)
        else:
            _settle(runner.attention.window, update, take)
    if take == width and not stem:
        return
    n = width - (stem + 1 if stem and take > stem else take)
    undo = snapshots[take - 1] if take < width else ()
    for dst, recorded, *indices in undo:
        if indices:
            dst.index_copy_(1, indices[0], recorded)
        else:
            dst.copy_(recorded)
    for i in runner.coeff:
        runner.private.layers[i].cumulative_length_linear.sub_(n)
    runner.position.sub_(n)


def _expert_plan(runner, width, tile):
    """Validate the private route shape and pin optional W3 columns."""
    from . import front

    layout = (
        front._LINKED_EXPERTS.get() if width in (32, 64, 128, 256, 512, 1024) else None
    )
    short = 2 <= width <= 8 and front._W3_NARROW.get()
    if short:
        layout = "narrow"
        if tile != 8 or runner is None or runner.front is None:
            raise ValueError("Narrow W3 experts require eight-slot jobs")
    elif layout is None:
        return None, None
    elif tile != 32 or runner.front is None:
        raise ValueError("Linked experts require 32-slot expert jobs")
    from . import batch

    if not short:
        batch._tiled_ready(runner)
    if width > 32 and not front._check_dense_jobs(runner.front, runner.device, False):
        raise RuntimeError("Compacted expert routing mismatch")
    if layout == "compact":
        return layout, None
    from . import moe, w3

    layers = runner.text.layers
    if len(layers) != 40:
        raise ValueError("Expected 40 Qwen4 expert layers")
    with front.w3_vectors() if short else front.w3_tile_vectors():
        if not all(moe._vector_pair(layer.mlp, width, tile=tile) for layer in layers):
            raise ValueError("Vector routes require cyclic W3 throughout the model")
    if layout == "vector":
        return layout, None
    weights = tuple(
        w for layer in layers for w in (layer.mlp.experts.up, layer.mlp.experts.down)
    )
    # Share a single 50 MiB allocation across all widths and QSA partners.
    # Both the decoder and each captured graph own its lifetime.
    plan = getattr(runner, "_linked_columns", None)
    if plan is None:
        plan = w3.ColumnPlan(weights)
        runner._linked_columns = plan
    if (
        plan.nbytes != 52428800
        or len(plan.columns) != 80
        or any(w not in plan.columns for w in weights)
        or not plan.ready()
    ):
        raise RuntimeError("Linked W3 column factors changed")
    return layout, plan


def _check_long(runner, expert_tile, attn_tile, rust_mixer, width):
    """Qualify only the unscreened 32K lossless and W3 column pipelines."""
    from . import front

    if not (
        runner is not None
        and runner.capacity == 32768
        and runner.head is None
        and runner.front is not None
        and not runner.rust_striped_k
        and expert_tile == attn_tile == 32
        and rust_mixer
        and front._LINKED_ROWS.get() == "fused"
        and front._LINKED_STATE.get()
        and front._LINKED_VOCAB128.get()
        and front._LINKED_SHARED.get()
        and front._LINKED_QSA.get()
        and (
            (width == 256 and front._QSA_BANDS.get())
            or front._FIXED_QSA.get() in (4, 8)
        )
        and front._REUSE_PREFLIGHT.get() is not None
        and (
            (
                not runner.rust_int8
                and front._LINKED_BF16.get()
                and front._LINKED_EXPERTS.get() is None
            )
            or (
                runner.rust_int8
                and front._LINKED_LAYOUT.get() == "quad"
                and front._LINKED_EXPERTS.get() == "column"
            )
        )
    ):
        raise ValueError(
            "256, 512 or 1024 positions need the unscreened 32K linked BF16 or W3 column profile"
        )
    if not front._check_linked_jobs(runner.front, runner.device, width):
        raise RuntimeError("Long expert route order changed")


class Block:
    def __init__(
        self,
        runner,
        width,
        taps,
        *,
        expert_tile=8,
        attn_tile=16,
        rust_mixer=False,
        _stem=0,
        _defer_leaf=False,
        _joint_leaf=False,
    ):
        if type(_joint_leaf) is not bool or (_joint_leaf and not _stem):
            raise ValueError("Shared leaf PLE requires a sibling pair")
        self._joint_leaf = _joint_leaf
        if type(_defer_leaf) is not bool or (
            _defer_leaf and (not _stem or getattr(runner, "_flex", None) is None)
        ):
            raise ValueError("Expected private buffered leaf verification")
        self.stem = _stem
        if type(_stem) is not int or (
            _stem
            and not (
                1 <= _stem <= 6
                and width == _stem + 2
                and runner is not None
                and runner.head is None
                and runner.rust_ple
            )
        ):
            raise ValueError("Expected an unscreened target with two leaf choices")
        if (
            type(attn_tile) is not int
            or attn_tile not in (16, 32)
            or (
                attn_tile == 32
                and (width not in (32, 64, 128, 256, 512, 1024) or runner is None)
            )
        ):
            raise ValueError("A 32-row attention panel needs linked verification")
        if attn_tile == 32:
            from .qkv import panel_ready

            if getattr(runner, "rust_int8", False):
                from . import int8_panel

                int8_modules = int8_panel.ready(runner)
            else:
                panel_ready(runner)
        if type(rust_mixer) is not bool or (
            rust_mixer
            and (width not in (32, 64, 128, 256, 512, 1024) or runner is None)
        ):
            raise ValueError("rust_mixer requires 32, 64, 128 or 256 linked positions")
        if rust_mixer:
            from . import mixer

            mixer.ready(runner)
        from . import front

        if width in (256, 512, 1024):
            _check_long(runner, expert_tile, attn_tile, rust_mixer, width)
        self.linked_rows = (
            front._LINKED_ROWS.get() if width in (32, 64, 128, 256, 512, 1024) else None
        )
        if self.linked_rows:
            from . import row_norm

            if not rust_mixer:
                raise ValueError("Joint row processing needs the linked Rust mixer")
            row_norm.check_rotary(runner.text.rotary_emb, runner.device)
        self.linked_state = (
            width in (32, 64, 128, 256, 512, 1024) and front._LINKED_STATE.get()
        )
        self.linked_shared = (
            width in (32, 64, 128, 256, 512, 1024) and front._LINKED_SHARED.get()
        )
        if self.linked_shared:
            from . import shared_panel

            shared_panel.check_capture(runner, min(width, 128))
        self.linked_bf16 = width in (128, 256, 512, 1024) and front._LINKED_BF16.get()
        self.bf16_panel = front._BF16_PANEL.get() if self.linked_bf16 else None
        self._bf16_panels = None
        if self.linked_bf16:
            from . import bf16_panel

            if attn_tile != 32 or runner.rust_int8 or runner.front is None:
                raise ValueError("Linked BF16 needs 32-row lossless projections")
            self._bf16_panels = bf16_panel.check_wave(runner)
        self.linked_layout = (
            front._LINKED_LAYOUT.get() if width in (128, 256, 512, 1024) else None
        )
        if self.linked_layout:
            if attn_tile != 32 or not runner.rust_int8:
                raise ValueError("Interleaving requires 32-row INT8 panels")
            self._bf16_panels = int8_panel.check_wave(
                runner, quad=self.linked_layout == "quad", modules=int8_modules
            )
        self.rust_vocab32 = (
            width in (32, 64, 128, 256, 512, 1024) and front._LINKED_VOCAB.get()
        )
        if self.rust_vocab32 and (
            runner is None
            or getattr(runner, "head", None) is not None
            or getattr(runner, "front", None) is None
            or runner.model.lm_head.packed.bits not in (4, 12)
        ):
            raise ValueError("Linked vocabulary requires a full W4 or lossless head")
        self.rust_vocab128 = (
            width in (128, 256, 512, 1024) and front._LINKED_VOCAB128.get()
        )
        if self.rust_vocab128 and not self.rust_vocab32:
            raise ValueError(
                "Linked 128-row vocabulary needs a full W4 or lossless head"
            )
        self._vocab_panel = None
        if self.rust_vocab128 and front._PREPARED_VOCAB.get():
            from . import vocab_panel

            self._vocab_panel = vocab_panel.prepare(runner)
        self.rust_mixer = rust_mixer
        self.attn_tile = attn_tile
        if (
            type(expert_tile) is not int
            or expert_tile not in (8, 32)
            or (
                expert_tile == 32
                and (width not in (32, 64, 128, 256, 512, 1024) or runner is None)
            )
        ):
            raise ValueError(
                "32-slot jobs require 32, 64, 128, 256, 512 or 1024 verification positions"
            )
        self.expert_tile = expert_tile
        if not (
            2 <= width <= 8
            or (
                width in (16, 32, 64, 128, 256, 512, 1024)
                and runner.capacity in (2048, 4096, 8192, 16384, 32768)
                and runner.front is not None
            )
        ):
            raise ValueError(
                "Use 2..8 positions or the 16/32/64/128/256/512/1024-position GB10 suffix path"
            )
        self.linked_experts, self._linked_columns = _expert_plan(
            runner, width, expert_tile
        )
        self.runner = runner
        self.width = width
        self.tokens = torch.ones((width, 1), device=runner.device, dtype=torch.long)
        self.graph = torch.cuda.CUDAGraph()
        self.buffer = getattr(runner, "_flex", None)
        # Accepting all candidates needs no rollback kernel if all FP32
        # updates already reside in the buffer. Linked graphs keep their
        # independent 16-row snapshots and always start materialized.
        # A fork needs a rollback even on its final physical row. Both
        # leaves are at the same logical position and advance it only once.
        self.buffered = (
            self.buffer is not None and width <= 16 and (not self.stem or _defer_leaf)
        )
        commit_all = width >= 3 and (not self.buffered or self.stem != 0)
        self._direct = front._LINKED_COMMIT.get() and width >= 32
        if self._direct and not (
            front._DEVICE_PREFLIGHT.get() and self.linked_state and not self.stem
        ):
            raise ValueError(
                "Use --device-preflight and linked 16-row state with direct commit"
            )
        self.back = (
            {}
            if self._direct
            else {i: torch.cuda.CUDAGraph() for i in range(1, width + commit_all)}
        )
        if self.linked_experts is not None:
            with (
                front.w3_vectors(
                    self.linked_experts == "narrow" or front._W3_VECTORS.get()
                ),
                front.w3_tile_vectors(
                    self.linked_experts in ("vector", "column", "reuse")
                ),
                front._column_tiles(
                    self._linked_columns,
                    reuse=self.linked_experts == "reuse" and width == 128,
                ),
            ):
                self._capture(taps)
        else:
            self._capture(taps)

    def _capture(self, taps):
        runner, width = self.runner, self.width
        expert_tile, attn_tile, rust_mixer = (
            self.expert_tile,
            self.attn_tile,
            self.rust_mixer,
        )
        from . import early_grams

        stream, self._retried_ple_stream = early_grams.capture_stream(runner.device)
        stream.wait_stream(runner.stream)
        with torch.cuda.stream(stream):
            for _ in range(_capture_passes(self) - 1):
                _, _, snapshots, pending = forward(
                    runner,
                    self.tokens,
                    taps,
                    expert_tile=expert_tile,
                    attn_tile=attn_tile,
                    rust_mixer=rust_mixer,
                    stem=self.stem,
                    defer_leaf=self.buffered and bool(self.stem),
                    joint_leaf=self._joint_leaf,
                )
                _commit(runner, snapshots, pending, width, 1, stem=self.stem)
            del snapshots, pending
        runner.stream.wait_stream(stream)
        mark = _CAPTURING.set(True)
        try:
            with torch.cuda.graph(self.graph, stream=stream):
                self.logits, self.features, self.snapshots, self.pending = forward(
                    runner,
                    self.tokens,
                    taps,
                    expert_tile=expert_tile,
                    attn_tile=attn_tile,
                    rust_mixer=rust_mixer,
                    stem=self.stem,
                    defer_leaf=self.buffered and bool(self.stem),
                    joint_leaf=self._joint_leaf,
                )
            # Keep all undo buffers live. A failed prediction is never repaired
            # by rereading a rounded state or by rerunning the target model.
            for i, rollback in self.back.items():
                with torch.cuda.graph(rollback, stream=stream):
                    _commit(
                        runner, self.snapshots, self.pending, width, i, stem=self.stem
                    )
        finally:
            _CAPTURING.reset(mark)
        if self._direct:
            from .linked_commit import _Plan

            self._commit_plan = _Plan(self)
            runner._commit_plans.append(self._commit_plan)

    def verify(self, current, proposal):
        if self._vocab_panel is not None and (
            self._vocab_panel is not self.runner._vocab_panel
            or not self._vocab_panel.ready(self.runner.model.lm_head)
        ):
            raise RuntimeError("Changed vocabulary on linked replay")
        if self._bf16_panels is not None and (
            self._bf16_panels is not self.runner._bf16_panels
        ):
            raise RuntimeError("Changed BF16 panels on linked replay")
        if self._linked_columns is not None and (
            self._linked_columns is not self.runner._linked_columns
            or not self._linked_columns.ready()
        ):
            raise RuntimeError("Invalid W3 columns on linked replay")
        if self.buffered:
            self.buffer.begin(self.width)
        elif self.buffer is not None:
            self.buffer.finish()
        self.tokens[:1].copy_(current)
        self.tokens[1:].copy_(proposal)
        self.graph.replay()
        return self.runner._score(self.logits)

    def commit(self, runner, n):
        if self.buffered:
            if self.stem:
                self.buffer.accept_leaf(n, self.stem)
            else:
                self.buffer.accept(n)
        if self._direct:
            self._commit_plan.commit(self, runner, n)
        elif n in self.back:
            self.back[n].replay()
        runner.length += min(n, self.stem + 1) if self.stem else n


# At long contexts the FP32 partials of 16 simultaneous rows exceed
# the useful cache working set. Use the original segmented path then.
PAIR_LIMIT = 6144


# A 16-row QSA stripe produces one 16x256 FP32 partial per query and
# 128 keys. Grouping fewer rows as the prefix grows bounds concurrent
# scratch traffic. These are launch choices, never limits on valid keys.
BANDS = (2560, 5632, 9216)


def _same_capture(base, short):
    for attr in (
        "linked_layout",
        "linked_rows",
        "linked_state",
        "rust_vocab32",
        "linked_bf16",
        "bf16_panel",
        "_bf16_panels",
        "_vocab_panel",
        "rust_vocab128",
        "linked_experts",
        "linked_shared",
        "_linked_columns",
    ):
        if getattr(base, attr) != getattr(short, attr):
            raise RuntimeError("Linked verifier options changed between captures")


def partition_linked(base, taps, *, _pending=None):
    """Capture two additional 128- or 256-row graphs for the 32K ranked cache."""
    runner = base.runner
    if (
        base.width not in (128, 256)
        or getattr(base, "paired", None) is None
        or getattr(base, "bands", None) is not None
        or getattr(base, "fixed", None) is not None
        or runner.rust_striped_k
        or runner.capacity != 32768
    ):
        raise ValueError("Use one paired 128- or 256-row graph with 32K unstriped keys")
    extra = {}
    for width in (8, 4):
        with runner.attention.compact_suffix(width=width) as seen:
            mid = Block(
                runner,
                base.width,
                taps,
                expert_tile=base.expert_tile,
                attn_tile=base.attn_tile,
                rust_mixer=base.rust_mixer,
            )
        if seen != [(32768, 16)] * (_capture_passes(mid) * 10 * (base.width // 16)):
            raise RuntimeError("Incomplete compact QSA capture")
        _same_capture(base, mid)
        if _pending is None:
            runner._preflight(mid)
        else:
            _pending.append(mid)
        extra[width] = mid
    # A constructor accepting pending graphs checks the set before returning.
    base.bands = extra
    return {k: 10 * (base.width // 16) for k in extra}


def band(end):
    if end <= BANDS[0]:
        return 16
    if end <= BANDS[1]:
        return 8
    if end <= BANDS[2]:
        return 4
    return 2


def pair_linked(base, taps, *, _pending=None):
    """Attach a separately captured and verified short-context graph."""
    runner = base.runner
    if (
        base.width not in (32, 64, 128, 256)
        or getattr(base, "paired", None) is not None
        or getattr(base, "fixed", None) is not None
        or runner.rust_striped_k
        or runner.capacity not in (4096, 8192, 16384, 32768)
    ):
        raise ValueError(
            "Paired QSA requires a linked verifier and ranked unstriped keys"
        )
    with runner.attention.paired_suffix() as seen:
        short = Block(
            runner,
            base.width,
            taps,
            expert_tile=base.expert_tile,
            attn_tile=base.attn_tile,
            rust_mixer=base.rust_mixer,
        )
    # Audit the warm-up pass(es) and the capture. Reject unqualified fallbacks
    # and a changed model layout before the first user request.
    if seen != [runner.capacity] * (_capture_passes(short) * 10 * (base.width // 16)):
        raise RuntimeError("Incomplete QSA pair capture")
    _same_capture(base, short)
    if _pending is None:
        runner._preflight(short)
    else:
        _pending.append(short)
    base.paired = short
    return len(seen) // _capture_passes(short)


def for_length(block, length):
    """Choose without reading the device position or computing a reference."""
    if getattr(block, "bands", None) is not None:
        width = band(length + block.width)
        if width == 16:
            return block.paired
        return block if width == 2 else block.bands[width]
    if (
        getattr(block, "paired", None) is not None
        and length + block.width <= PAIR_LIMIT
    ):
        return block.paired
    return block
