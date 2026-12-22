"""Synchronous, independent requests sharing reads of the same GB10 weights.

Only dense projections, expert projections and their pointwise operations
may see consecutive request rows. Attention, convolution and positional
state remain disjoint. Optional grouped prefill shares routed experts only.
"""

from threading import get_ident
from time import perf_counter_ns

import torch

from . import int8_panel, lexical, moe, pairs, prefill_group, row_norm, small, target
from .chains import Chains
from .checks import _CAPTURING
from .decoder import Decoder
from .qkv import Projection, joint, panel_parts, panel_ready
from .stream import _check


def _linear_many(parts, i, layer, ys, projected=None, *, panel=False, raw=False):

    runner = parts[0].runner
    if projected is not None:
        qkv, z = zip(*projected, strict=True)
    elif type(layer.in_proj_z.packed) is Projection:
        merged = ys[0] if len(ys) == 1 else torch.cat(ys)
        a, b = joint(merged, layer.in_proj_qkv.packed, layer.in_proj_z.packed)
        sizes = [t.size(0) for t in ys]
        qkv, z = a.split(sizes), b.split(sizes)
    else:
        qkv = pairs.forward(runner.front, layer.in_proj_qkv, ys)
        z = pairs.forward(runner.front, layer.in_proj_z, ys)
    rows = []
    for p, q, gate, x in zip(parts, qkv, z, ys, strict=True):
        history, state, length = p.states[i]
        ab = (
            runner.delta[layer].project(x)
            if runner.delta is not None
            else small.coefficients(layer, x)
        )
        stripe = getattr(p, "_pending_state", None)
        values = runner.attention.window.independent(
            q,
            ab,
            layer.conv1d.weight,
            history,
            state,
            runner.coeff[i],
            runner.tables,
            **({} if stripe is None else {"pending": stripe[i]}),
        )
        length.add_(1)
        normalized = layer.norm(values.view(-1, 128), gate.view(-1, 128))
        rows.append(normalized.view(x.size(0), 1, 4096))
    if raw:
        return rows
    if panel:
        return int8_panel.outputs(runner.front, layer.out_proj, rows)
    return pairs.forward(runner.front, layer.out_proj, rows)


def _indexed_many(parts, i, op, ys, angles, projected=None, *, panel=False):

    rows = []
    runner = parts[0].runner
    qs = (
        pairs.forward(runner.front, op.q_proj, ys)
        if projected is None
        else [x for (x,) in projected]
    )
    for group, y, angle, query in zip(parts, ys, angles, qs, strict=True):
        kv, index = moe.projections(op, y, runner.capacity > 2048, runner.gate_kv)
        if i in group.indexed:
            z = group.indexed[i].append(op, query, kv, index, angle, group.positions)
        else:
            outputs = []
            for j, slot in enumerate(group.slots):
                out, _, _ = runner.attention.causal.append(
                    slot.prefixes[i],
                    op,
                    query[j : j + 1],
                    kv[j : j + 1],
                    index[j : j + 1],
                    angle[j],
                    slot.position,
                )
                outputs.append(out)
            z = torch.cat(outputs)
        rows.append(z)
    if panel:
        return int8_panel.outputs(runner.front, op.o_proj, rows)
    return pairs.forward(runner.front, op.o_proj, rows)


def _start(group):
    runner = group.runner
    tokens = group.tokens
    x = runner.text.embed_tokens(tokens)
    angles = [
        runner.text.rotary_emb(x[j : j + 1], slot.position.view(1, 1, 1))
        for j, slot in enumerate(group.slots)
    ]
    if group.indexed:
        angles = tuple(torch.cat(rows, 0) for rows in zip(*angles, strict=True))
    return x.repeat(1, 1, 4), angles


def _residual_many(runner, op, inputs):

    if len(inputs) == 1:
        return zip(
            *(target._residual(runner.attention, op, x, runner.tables) for x in inputs),
            strict=True,
        )
    y, f = target._residual(
        runner.attention, op, torch.cat(tuple(inputs)), runner.tables
    )
    return y.chunk(2), f.chunk(2)


def _attn_inputs(parts, i, layer, values):
    runner = parts[0].runner
    if i == 1:
        values = [
            lexical.independent(p.slots, layer.ple, x, p.tokens)
            for p, x in zip(parts, values, strict=True)
        ]
    ys, fs = _residual_many(runner, layer.attn_hyper_connection, values)
    return values, ys, fs


def _attn_outputs(parts, i, layer, values, ys, fs, angles, projected=None):
    runner = parts[0].runner
    if i in runner.prefixes:
        zs = _indexed_many(parts, i, layer.self_attn, ys, angles, projected)
    else:
        zs = _linear_many(parts, i, layer.linear_attn, ys, projected)
    return _post_attention(runner, layer, values, zs, fs)


def _post_attention(runner, layer, values, zs, fs):
    xs = [small.join(x, z, f) for x, z, f in zip(values, zs, fs, strict=True)]
    ys, fs = _residual_many(runner, layer.mlp_hyper_connection, xs)
    return zip(xs, ys, fs, strict=True)


def _step(parts, i, layer, values, angles):
    ready = _attn_inputs(parts, i, layer, values)
    return _attn_outputs(parts, i, layer, *ready, angles)


def _int8_attention(group, i, op, indexed, activations, angles, pair):
    """Two adjacent stripes share 110 INT8 projections, never state."""
    both = slice(pair[0].start, pair[1].stop)
    projected = int8_panel.inputs(group.runner.front, op, activations, indexed)
    if indexed and getattr(group, "_qsa", None) is not None:
        owner = group._qsa.select(both)
        positions = group.positions[8 * both.start : 8 * both.stop]
        return owner.attend(
            group, i, op, activations, angles[both], projected, positions
        )
    if indexed:
        return _indexed_many(
            group.parts[both], i, op, activations, angles[both], projected, panel=True
        )
    return _linear_many(group.parts[both], i, op, activations, projected, panel=True)


def _steps(group, i, layer, values, angles):
    # Attention and mixing still use their original eight- and sixteen-row
    # shapes. Only independent projection rows meet across stripes.
    parts, stripes = group.parts, group.stripes
    if group.attn_tile == 16:
        for span in stripes:
            yield from _step(parts[span], i, layer, values[span], angles[span])
        return
    indexed = i in group.runner.prefixes
    op = layer.self_attn if indexed else layer.linear_attn
    for lo in range(0, len(stripes), 2):
        pair = stripes[lo : lo + 2]
        if len(pair) == 1:
            span = pair[0]
            yield from _step(parts[span], i, layer, values[span], angles[span])
            continue
        ready = [_attn_inputs(parts[s], i, layer, values[s]) for s in pair]
        activations = [y for _, ys, _ in ready for y in ys]
        if getattr(group, "int8_tile", False):
            # Do not merge attention states or change the two residual mixers.
            # Only the input and output matrix reads span the two stripes.
            outputs = _int8_attention(group, i, op, indexed, activations, angles, pair)
            at = 0
            for xs, ys, fs in ready:
                end = at + len(ys)
                yield from _post_attention(group.runner, layer, xs, outputs[at:end], fs)
                at = end
            continue
        projected = panel_parts(op, activations, indexed)
        at = 0
        for s, inputs in zip(pair, ready, strict=True):
            end = at + len(inputs[1])
            yield from _attn_outputs(
                parts[s], i, layer, *inputs, angles[s], projected[at:end]
            )
            at = end


def _interleaved(group, i, op, indexed, ys, angles):
    # Only stateless matrix products span all four panels. QSA, gate/KV,
    # convolution and DeltaNet still update exactly 32, 16 or eight rows.
    binding = group.runner.front
    device = group.runner.device
    x = row_norm.coalesce(ys, 2048, device)
    ops = (op.q_proj,) if indexed else (op.in_proj_qkv, op.in_proj_z)
    quad = getattr(group, "quad", False)
    columns = int8_panel.project(binding, x, *ops, interleaved=True, quad=quad)
    projected = tuple(zip(*(t.split(8) for t in columns), strict=True))
    if indexed:
        rows = []
        for start in range(0, 16, 4):
            span = slice(start, start + 4)
            owner = group._qsa.select(span)
            positions = group.positions[8 * start : 8 * start + 32]
            rows.append(
                owner.attend(
                    group,
                    i,
                    op,
                    ys[span],
                    angles[span],
                    projected[span],
                    positions,
                    raw=True,
                )
            )
        hidden, out = torch.cat(rows), op.o_proj
    else:
        rows = _linear_many(group.parts, i, op, ys, projected, raw=True)
        hidden, out = row_norm.coalesce(rows, 4096, device), op.out_proj
    (output,) = int8_panel.project(binding, hidden, out, interleaved=True, quad=quad)
    return output.split(8)


def _mixed_steps(group, i, layer, values, angles, normalized=None):
    """Share the mixer matrices only. Keep attention states in their stripes."""
    runner, parts, stripes = group.runner, group.parts, group.stripes
    if i == 1 and getattr(group, "_group_ple", None) is not None:
        values = group._group_ple.forward(group, layer.ple, values)
    elif i == 1:
        values = [
            lexical.independent(p.slots, layer.ple, x, p.tokens)
            for p, x in zip(parts, values, strict=True)
        ]
    if normalized is None:
        ys, fs = target._mixed_residual(runner, layer.attn_hyper_connection, values)
    else:
        if i < 2:
            raise RuntimeError("Do not reuse a norm across the lexical update")
        ys, fs = target._mixed_normalized(
            runner, layer.attn_hyper_connection, normalized
        )
    indexed = i in runner.prefixes
    op = layer.self_attn if indexed else layer.linear_attn
    span = group.attn_tile // 16
    outputs = []
    if getattr(group, "interleaved", False):
        outputs = _interleaved(group, i, op, indexed, ys, angles)
        stripes = ()
    for start in range(0, len(stripes), span):
        pair = stripes[start : start + span]
        if len(pair) == 2 and getattr(group, "int8_tile", False):
            activations = [v for s in pair for v in ys[s]]
            outputs.extend(
                _int8_attention(group, i, op, indexed, activations, angles, pair)
            )
            continue
        projected = (
            panel_parts(op, [v for s in pair for v in ys[s]], indexed)
            if len(pair) == 2
            else None
        )
        at = 0
        for s in pair:
            end = at + len(ys[s])
            row = None if projected is None else projected[at:end]
            if indexed:
                z = _indexed_many(parts[s], i, op, ys[s], angles[s], row)
            else:
                z = _linear_many(parts[s], i, op, ys[s], row)
            outputs.extend(z)
            at = end
    if getattr(group, "row_norm", False):
        xs, norm = row_norm.project(
            runner.front, layer.mlp_hyper_connection, values, outputs, fs
        )
        ys, fs = target._mixed_normalized(runner, layer.mlp_hyper_connection, norm)
    else:
        xs = [small.join(x, y, f) for x, y, f in zip(values, outputs, fs, strict=True)]
        ys, fs = target._mixed_residual(runner, layer.mlp_hyper_connection, xs)
    return zip(xs, ys, fs, strict=True)


def _body(group):
    runner = group.runner
    parts = group.parts
    values, angles = (
        zip(*(_start(p) for p in parts), strict=True)
        if getattr(group, "_group_ple", None) is None
        else group._group_ple.start(group)
    )
    normalized = None
    for i, layer in enumerate(runner.text.layers):
        if group.rust_mixer:
            stages = _mixed_steps(group, i, layer, values, angles, normalized)
        elif len(group.stripes) == 1:
            stages = _step(parts, i, layer, values, angles)
        else:
            stages = _steps(group, i, layer, values, angles)
        xs, inputs, weights = zip(*stages, strict=True)
        if len(group.stripes) == 1:
            outputs = moe.independent(
                layer.mlp, inputs, runner.tables, runner.front, runner.gate_kv
            )
        elif not group.combine_experts:
            outputs = [
                out
                for span in group.stripes
                for out in moe.independent(
                    layer.mlp, inputs[span], runner.tables, runner.front, runner.gate_kv
                )
            ]
        else:
            outputs = moe.many(
                layer.mlp,
                inputs,
                group.stripes,
                runner.tables,
                runner.front,
                runner.gate_kv,
                group._live,
                expert_tile=group.expert_tile,
                **({"compact_jobs": True} if group.compact_jobs else {}),
            )
        # Layer zero feeds PLE before its next norm. Never carry a
        # precomputed norm across that change to the hidden state.
        if getattr(group, "row_norm", False) and i > 0:
            op = (
                runner.text.layers[i + 1].attn_hyper_connection
                if i + 1 < len(runner.text.layers)
                else runner.text.hyper_connection_mixer
            )
            values, normalized = row_norm.project(
                runner.front, op, xs, outputs, weights
            )
        else:
            values = [
                small.join(x, y, f)
                for x, y, f in zip(xs, outputs, weights, strict=True)
            ]
            normalized = None

    op = runner.text.hyper_connection_mixer
    if normalized is not None:
        features, _ = target._mixed_normalized(runner, op, normalized)
    elif group.rust_mixer:
        features, _ = target._mixed_residual(runner, op, values)
    else:
        features = [
            target._residual(runner.attention, op, x, runner.tables)[0] for x in values
        ]
    if runner.head is not None:
        results = features
    elif group.rust_vocab32:
        results = [pairs.vocabulary(runner.front, runner.model.lm_head, features)]
    else:
        results = [
            t
            for span in group.stripes
            for t in pairs.forward(runner.front, runner.model.lm_head, features[span])
        ]
    group.positions.add_(1)
    return torch.cat(results) if len(results) > 1 else results[0]


class _Part:
    """Views of a batch with at most eight rows per independent attention call."""

    def __init__(self, group, span):
        runner = self.runner = group.runner
        self.slots = group.slots[span]
        self.positions = group.positions[span]
        self.tokens = group.tokens[span]
        self.states = {i: _states(self.slots, i) for i in runner.coeff}
        updates = getattr(group, "_state_plan", None)
        self._pending_state = (
            None
            if updates is None
            else {i: updates.bind(state) for i, (_, state, _) in self.states.items()}
        )
        self.indexed = {}
        if getattr(group, "_qsa", None) is not None:
            self.indexed = group._qsa.part(span)
        elif runner.capacity == runner.attention.bounded.CAPACITY:
            self.indexed = {
                i: runner.attention.independent.Group(
                    [slot.prefixes[i] for slot in self.slots]
                )
                for i in runner.prefixes
            }


class _Slot:
    """Each cache is private to a single row, including PLE and QSA tails."""

    _load = Decoder._load
    _views = Decoder._views

    def __init__(self, runner, position, seed, *, warm=None):
        self.position = position
        self.prefixes = {
            i: runner.attention.bounded.Prefix(runner.device, runner.capacity)
            for i in runner.prefixes
        }
        if warm is None:
            self.private, n = runner._prefill(seed).cache, seed.size(1)
        else:
            self.private, n = warm
        self._load(self.private, n)


def _states(slots, layer):
    # Bind the Qwen4 cache fields to nonoverlapping views of shared allocations.
    # A load through Decoder._load now resets exactly one row of each tensor.
    records = [s.private.layers[layer] for s in slots]
    hist = torch.cat([l.conv_states[0] for l in records])
    state = torch.cat([l.recurrent_states[0] for l in records])
    length = torch.stack([l.cumulative_length_linear.view(()) for l in records])
    for j, entry in enumerate(records):
        entry.conv_states[0] = hist[j : j + 1]
        entry.recurrent_states[0] = state[j : j + 1]
        entry.cumulative_length_linear = length[j].view_as(
            entry.cumulative_length_linear
        )
    return hist, state, length


def _available(runner):
    if (
        runner.closed
        or runner.busy
        or runner.predictor is not None
        or get_ident() != runner.owner
        or runner.stream != torch.cuda.current_stream(runner.device)
        or not runner._ready()
    ):
        raise RuntimeError("Use the active, idle, single-owner stream without a draft")


def _check_prompts(prompts, n, count, device, capacity):
    if (
        not isinstance(prompts, (list, tuple))
        or len(prompts) != n
        or type(count) is not int
        or count <= 0
    ):
        raise ValueError("Expected a prompt per slot and a positive token limit")
    for x in prompts:
        if not (
            isinstance(x, torch.Tensor)
            and x.dtype == torch.int64
            and x.ndim == 2
            and x.size(0) == 1
            and x.size(1) > 0
            and x.device == device
            and x.is_contiguous()
            and not x.is_neg()
            and x.size(1) + count - 1 <= capacity
        ):
            raise ValueError("Use bounded unpadded contiguous single-prompt IDs")
    ids = torch.cat(prompts, dim=1)
    if not bool(((ids >= 0) & (ids < 248320)).all()):
        raise ValueError("Token ID outside the Qwen4 vocabulary")


def _parts(width):
    # The second slice can be shorter. Tensor.chunk(2) gives the same
    # boundaries on reassembly, including the last group of a CLI request.
    if type(width) is not int or not 2 <= width <= 16:
        raise ValueError("Use 2..16 independent prompts")
    span = width if width <= 8 else (width + 1) // 2
    return tuple(slice(i, min(i + span, width)) for i in range(0, width, span))


def _layout(width):
    """Group balanced dense projections, then split for per-slot attention.

    A stripe contains one or two parts in the exact proportions expected by
    Tensor.chunk(2). Different stripes can have different sizes. In particular
    never split 17 into 16 + 1, as one row lacks a batch attention graph.
    """
    if type(width) is not int or not 2 <= width <= 128:
        raise ValueError("Use 2..128 independent prompts")
    count = (width + 15) // 16
    size, extra = divmod(width, count)
    parts, stripes = [], []
    offset = 0
    for i in range(count):
        n = size + int(i < extra)
        first = len(parts)
        for span in _parts(n):
            parts.append(slice(offset + span.start, offset + span.stop))
        stripes.append(slice(first, len(parts)))
        offset += n
    return tuple(parts), tuple(stripes)


def _expert_layout(runner):
    """Only accept eight-slot native routes if every projection implements them."""
    from . import checks, microscale, mixed, trellis, w3
    from .exponent import Exponents

    layers = runner.text.layers
    if len(layers) != 40:
        return False
    native = 0
    packed = 0
    has_w2 = False
    micro = 0
    for layer in layers:
        ex = layer.mlp.experts
        for w, shape in zip((ex.up, ex.down), checks.PROJECTIONS, strict=True):
            if type(w) is Exponents:
                native += 1
            elif type(w) is trellis.Expert:
                if (
                    w3.validate(w, transformed=True, allow_w2=True) != shape
                    or w.low.device != runner.device
                ):
                    return False
                packed += 1
                has_w2 |= w.bits == 2
            elif type(w) in (microscale.Expert, mixed.Expert):
                if (
                    not w.fragment_words
                    or w.check() != shape
                    or w.low.device != runner.device
                    or not checks.supported(runner.device)
                ):
                    return False
                micro += 1
            else:
                return False
    # W3 and P4 use the same 8-way expert selection and row indices
    # for both tile widths. Reject mixed exponents and W2 + P4 before capture.
    return 80 in (native, packed) or (micro + packed == 80 and not has_w2)


def _wide_ready(runner, *, linked=False):
    if (
        type(linked) is not bool
        or type(runner.capacity) is not int
        or runner.capacity
        not in ((2048, 4096, 8192, 16384, 32768) if linked else (2048,))
        or runner.front is None
        or not _expert_layout(runner)
    ):
        raise ValueError(
            "Linked verification requires lossless Rust, cyclic Rust W2/W3 or microscaled experts"
            if linked
            else "17..128 requests require lossless Rust, cyclic Rust W2/W3 or microscaled experts and capacity 2048"
        )


def _tiled_ready(runner, skip_idle=False):
    from . import front
    from .exponent import Exponents

    if not _expert_layout(runner) or any(
        type(x) is Exponents and (x.paired or x.vectorized)
        for layer in runner.text.layers
        for x in (layer.mlp.experts.up, layer.mlp.experts.down)
    ):
        raise ValueError(
            "32-slot jobs require ordinary Rust exponents, cyclic Rust or microscaled experts"
        )
    if not front._check_tiles(runner.front, runner.device, skip_idle):
        raise RuntimeError("Invalid 32-slot expert job")


def _mask(active):
    """Signed storage for one bit per row, including the high bit of row 63."""
    bits = sum(1 << j for j, running in enumerate(active) if running)
    return bits - (1 << 64) if bits & (1 << 63) else bits


class Batch:
    """Use inside the parent accelerated decoder's context, on its owning stream."""

    _live = None
    prefill_group = 1
    _prompt_projections = None
    _prefill_qualified = False
    _mask_value = None
    _mask_trace = None
    _tails = ()
    expert_tile = 8
    compact_jobs = False
    attn_tile = 16
    rust_screen = False
    rust_mixer = False
    rust_vocab32 = False
    _column_plan = _captured_columns = None
    _group_ple = _captured_ple = None
    _qsa = _captured_qsa = None
    row_norm = False

    def _check_columns(self):
        if self._qsa is not self._captured_qsa:
            raise RuntimeError("The captured QSA plan changed")
        if self._qsa is not None:
            self._qsa.check(self.slots)
        if self._group_ple is not self._captured_ple:
            raise RuntimeError("The captured PLE plan changed")
        if self._group_ple is not None:
            self._group_ple.check(self.slots)
        if self._captured_columns is not self._column_plan or (
            self._column_plan is not None and not self._column_plan.ready()
        ):
            raise RuntimeError("W3 column factors changed after graph capture")

    def __init__(
        self,
        runner,
        width,
        *,
        combine_experts=True,
        skip_idle=False,
        expert_tile=8,
        compact_jobs=False,
        attn_tile=16,
        rust_screen=False,
        rust_mixer=False,
        rust_vocab32=False,
        group_ple=False,
        row_norm=False,
        group_qsa=False,
        rust_group_qsa=False,
        interleaved=False,
        quad=False,
        _separate=False,
    ):
        groups, self.stripes = _layout(width)
        if type(interleaved) is not bool or (
            interleaved and (width != 128 or rust_group_qsa is not True)
        ):
            raise ValueError("Interleaved attention needs 128 slots with Rust QSA")
        if type(quad) is not bool or (quad and not interleaved):
            raise ValueError("Four-channel projections require 128 interleaved slots")
        self.interleaved = interleaved
        self.quad = quad
        if type(rust_group_qsa) is not bool or (
            rust_group_qsa and group_qsa is not True
        ):
            raise ValueError("Rust attention requires grouped QSA")
        if type(group_qsa) is not bool or (
            group_qsa
            and (
                width not in (32, 128)
                or rust_mixer is not True
                or attn_tile != 32
                or runner.capacity != 2048
            )
        ):
            raise ValueError(
                "Grouped QSA needs 32 or 128 slots, INT8 attention and Rust mixers"
            )
        if type(row_norm) is not bool or (
            row_norm and (width % 32 or rust_mixer is not True)
        ):
            raise ValueError(
                "Row normalization requires 32, 64, 96 or 128 slots and Rust mixers"
            )
        self.row_norm = row_norm
        if type(group_ple) is not bool or (
            group_ple
            and (
                width % 32
                or rust_mixer is not True
                or attn_tile != 32
                or runner.capacity != 2048
            )
        ):
            raise ValueError(
                "Grouped PLE requires 32, 64, 96 or 128 slots, 32-row attention, 2048 positions and Rust mixers"
            )
        # The internal control keeps four ordinary routers in a 64-slot graph.
        if type(combine_experts) is not bool:
            raise ValueError("Expected a Boolean expert grouping switch")
        if type(skip_idle) is not bool or (
            skip_idle and (not 17 <= width <= 64 or not combine_experts)
        ):
            raise ValueError("Skipping idle experts needs the 17..64 slot Rust router")
        if (
            type(expert_tile) is not int
            or expert_tile not in (8, 32)
            or (expert_tile == 32 and (width <= 16 or not combine_experts))
        ):
            raise ValueError("32 slots require 17..128 requests and combined experts")
        if type(compact_jobs) is not bool or (
            compact_jobs and (width <= 32 or expert_tile != 32)
        ):
            raise ValueError(
                "Use compact_jobs with expert_tile=32 and 33..128 requests"
            )
        self.compact_jobs = compact_jobs
        if type(rust_screen) is not bool or (
            rust_screen
            and (
                width < 16
                or runner.front is None
                or runner.head is None
                or runner.head.index.order is None
            )
        ):
            raise ValueError(
                "Use rust_screen with 16..128 positions and a 4-bit Rust screen"
            )
        if (
            type(attn_tile) is not int
            or attn_tile not in (16, 32)
            or (attn_tile == 32 and width <= 16)
        ):
            raise ValueError("Use --attn-tile 32 with 17..128 requests")
        if type(rust_mixer) is not bool or (rust_mixer and width <= 16):
            raise ValueError("Use rust_mixer with 17..128 concurrent requests")
        if type(rust_vocab32) is not bool or (
            rust_vocab32
            and (
                width % 32 != 0
                or rust_screen
                or runner.head is not None
                or runner.front is None
            )
        ):
            raise ValueError("Use 32-row vocabulary groups without screening")
        if rust_vocab32:
            bits = runner.model.lm_head.packed.bits
            if bits not in (4, 12):
                raise ValueError("Use 32, 64, 96 or 128 W4 or lossless slots")
        self.rust_vocab32 = rust_vocab32
        self.rust_mixer = rust_mixer
        self.attn_tile = attn_tile
        self.rust_screen = rust_screen
        self.expert_tile = expert_tile
        self.combine_experts = combine_experts
        self.part_sizes = tuple(s.stop - s.start for s in groups)
        _available(runner)
        if width > 16:
            _wide_ready(runner)
        self.runner = runner
        self._prefill_groups = {}
        self.width = width
        device = runner.device
        self.int8_tile = False
        if attn_tile == 32:
            from .symmetric import Symmetric

            if type(runner.text.layers[0].linear_attn.in_proj_qkv.packed) is Symmetric:
                int8_panel.ready(runner)
                if self.interleaved:
                    int8_panel.check_wave(runner, quad=quad)
                self.int8_tile = True
            else:
                panel_ready(runner)
        if group_ple:
            from .trellis import Table

            if (
                not self.int8_tile
                or type(runner.text.layers[1].ple.ple_embedding.ngram_embedding)
                is not Table
            ):
                raise ValueError(
                    "Grouped PLE requires INT8 attention and a resident trellis table"
                )
        if rust_mixer:
            from . import mixer

            mixer.ready(runner)
        if expert_tile == 32:
            _tiled_ready(runner, skip_idle)
            if compact_jobs:
                from . import front

                if not front._check_dense_jobs(runner.front, runner.device, skip_idle):
                    raise RuntimeError("Compacted expert routing mismatch")
        if skip_idle:
            from . import front

            if not front._check_live(runner.front, device):
                raise RuntimeError("Live expert planner failed its slot check")
            # Fixed address captured by all layers of the graph. Only the
            # owning stream updates it, before the corresponding replay.
            self._live = torch.full((1,), -1, dtype=torch.int64, device=device)
        self.positions = torch.zeros(width, device=device, dtype=torch.int64)
        self.tokens = (torch.arange(width, device=device) * 113 + 705).reshape(width, 1)
        seeds = [
            (torch.arange(11 + j, device=device) * 71 + 39 + j).view(1, -1)
            for j in range(width)
        ]
        # Only the synthetic construction changes. Rows retain private
        # state. The _separate switch is the original benchmark control.
        chains = Chains(runner, seeds) if width > 16 and not _separate else None
        self.slots = [
            _Slot(
                runner,
                self.positions[j : j + 1],
                seed,
                warm=chains.warm(j) if chains is not None else None,
            )
            for j, seed in enumerate(seeds)
        ]
        delta = getattr(runner.attention, "batch_delta", None)
        self._state_plan = None if delta is None else delta.plan(device)
        if group_qsa:
            from .group_qsa import Heads, Wave

            if not self.int8_tile:
                raise ValueError("Grouped QSA requires INT8 queries and outputs")
            owner = Heads if width == 32 else Wave
            self._qsa = self._captured_qsa = owner(
                runner, self.slots, rust=rust_group_qsa
            )
        self.parts = tuple(_Part(self, span) for span in groups)
        if group_ple:
            from .group_ple import Rows

            if not all(part.indexed for part in self.parts):
                raise ValueError("Grouped PLE requires indexed attention groups")
            self._group_ple = self._captured_ple = Rows(runner, self.slots)
        self._capture(groups, chains if chains is not None else seeds)

    def _capture(self, groups, seeds):
        runner = self.runner
        device = runner.device
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(runner.stream)
        with torch.cuda.stream(stream):
            for _ in range(2):
                _body(self)
        runner.stream.wait_stream(stream)
        mark = _CAPTURING.set(True)
        try:
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = _body(self)
        finally:
            _CAPTURING.reset(mark)
        if self.rust_screen:
            self.head_sizes = runner.head.panels(self.output, runner.front)
        elif runner.head is not None:
            for span in groups:
                if span.stop - span.start not in runner.head.graphs:
                    runner.head.prepare(self.output[span])
        self._preflight(seeds)
        self.arrivals = []
        self.events = []
        self.queue_steps = 0
        self.transitions = []

    @property
    def pending_state_bytes(self):
        """Reserved FP32 factors and the step command, in bytes."""
        return 0 if self._state_plan is None else self._state_plan.nbytes

    def _release(self):
        try:
            if (plan := getattr(self, "_state_plan", None)) is not None:
                plan.finish()
        finally:
            self.runner.busy = False

    def enable_compact_tail(self):
        """Capture smaller graphs for generate_queue(), sharing live state."""
        from . import drain

        _available(self.runner)
        if self._qsa is not None:
            raise ValueError("Grouped QSA uses fixed 32-row panels")
        if not self._tails:
            self._tails = drain.prepare(self)
        return self

    def _sync_live(self, active):
        if self._live is not None:
            value = _mask(active)
            if self._mask_trace is not None:
                self._mask_trace.append(value)
            if value != self._mask_value:
                self._live.fill_(value)
                self._mask_value = value

    def _score(self, full):
        runner = self.runner
        if runner.head is None:
            return self.output
        split = self.output.split(
            self.head_sizes if self.rust_screen and not full else self.part_sizes
        )
        if full:
            scores = [target._linear(runner.model.lm_head, x) for x in split]
        elif len(split) == 1:
            return runner.head.select(self.output)
        else:
            # The head graph reuses an output buffer. Save each slab before
            # replaying the same graph for the next slab of requests.
            scores = [runner.head.select(x).clone() for x in split]
        return torch.cat(scores) if len(scores) > 1 else scores[0]

    def _preflight(self, seeds):
        if isinstance(seeds, Chains):
            seeds.check(self)
            return
        runner = self.runner
        # Input lengths span the four QSA phases. Compare independent
        # executions to detect accidental sequence semantics in any operator.
        for j, seed in enumerate(seeds):
            self.slots[j]._load(runner._prefill(seed).cache, seed.size(1))
        self.graph.replay()
        scores = self._score(True)
        for j, seed in enumerate(seeds):
            cache = runner._prefill(seed).cache
            runner._load(cache, seed.size(1))
            ref = runner._step(self.tokens[j : j + 1])
            _check(scores[j : j + 1], ref, "independent logits")
            slot = self.slots[j]
            slot.length += 1
            for (name, got, _), (key, want, _) in zip(
                slot._views(cache), runner._views(cache), strict=True
            ):
                if key != name:
                    raise RuntimeError("Cache layout changed")
                _check(got, want, name)

    @torch.inference_mode()
    def prepare_prefill_group(self, lengths):
        """Opt in to one exact ordered length tuple for ordinary FIFO admission.

        Only stores a private graph and its buffers. No prompt or answer is
        supplied to preparation. Other lengths keep using ordinary prefill.
        """
        from . import group_graph

        _available(self.runner)
        _wide_ready(self.runner)
        if self._prompt_projections is not None:
            raise ValueError(
                "Disable shared projections before capturing a padded group"
            )
        group_graph.validate(self, lengths)
        if lengths not in self._prefill_groups:
            self.runner.busy = True
            try:
                self._prefill_groups[lengths] = group_graph.Plan(self.runner, lengths)
            finally:
                self.runner.busy = False
        return self

    @torch.inference_mode()
    def clear_prefill_groups(self):
        """Release this worker's prefill graph storage on the owner stream."""
        _available(self.runner)
        self._prefill_groups.clear()

    def set_prefill_group(self, width=1, *, projections=None):
        """Share routing jobs at admission time.

        For 32-slot W3 batches, 'join' shares large prefill matrices.
        'cut' also partitions the output projection by the original K span
        and supports 32 or 128 W3 slots.
        'chunk' adds a grouped convolution and DeltaNet recurrence to
        'cut' for eight or sixteen W3 prompts of 33..64 or 65..128
        tokens. Other groups keep the 'cut' behavior.
        'bf16-cut' applies the latter to lossless batches of 128. Outside
        33..128 (W3) or 33..512 (lossless), keep ordinary prefill.
        Changing the option qualifies dummy prompts, never user input.
        """
        if projections is not None and (
            type(projections) is not str
            or projections not in ("join", "cut", "bf16-cut", "chunk")
            or width not in (8, 16)
            or self.width
            not in {
                "join": (32,),
                "cut": (32, 128),
                "chunk": (32, 128),
                "bf16-cut": (128,),
            }[projections]
            or self._prefill_groups
        ):
            raise ValueError(
                "Use join or cut or chunk with 32 slots, cut or chunk or bf16-cut with 128 slots, groups of 8 or 16 and no padded graphs"
            )
        if type(width) is not int or not 1 <= width <= 16:
            raise ValueError("Use a prefill group of 1..16 requests")
        _available(self.runner)
        if width > 1:
            _wide_ready(self.runner)
            if not self._prefill_qualified:
                prefill_group.qualify(self)
                self._prefill_qualified = True
        current = self._prompt_projections
        if projections is None:
            current = None
        elif (
            current is None
            or current.cuts != (projections != "join")
            or current.exact != (projections == "bf16-cut")
            or getattr(current, "chunks", False) != (projections == "chunk")
        ):
            from .prefill_join import Projections

            with torch.inference_mode():
                current = (
                    Projections(self.runner, cuts=True, exact=True)
                    if projections == "bf16-cut"
                    else Projections(self.runner, cuts=True, chunks=True)
                    if projections == "chunk"
                    else Projections(self.runner, cuts=projections == "cut")
                )
                prefill_group.qualify(self, projections=current)
        self._prompt_projections = current
        self.prefill_group = width
        return self

    def generate(self, prompts, count, *, fixed=False, output_logits=False):
        """Return generated IDs and optional per-request BF16 logits.

        Prefill unpadded prompts with private state. Stopped requests contribute
        no further outputs. Later writes to those private scratch slots are
        discarded. All slots are reloaded at the next call.
        """
        r = self.runner
        _available(r)
        self._check_columns()
        if type(fixed) is not bool or type(output_logits) is not bool:
            raise ValueError("Expected boolean output controls")
        _check_prompts(prompts, self.width, count, r.device, r.capacity)
        r.busy = True
        try:
            return self._run(prompts, count, fixed, output_logits)
        finally:
            self._release()

    def _run(self, prompts, count, fixed, save):
        r = self.runner
        self.arrivals = []
        self.events = []
        self.queue_steps = 0
        initial = list(prefill_group.load(self, range(self.width), prompts))
        out = [[] for _ in self.slots]
        recorded = [[] for _ in self.slots]
        active = [True] * self.width
        scores = torch.cat(initial)
        for i in range(count):
            if i:
                self._sync_live(active)
                if (plan := getattr(self, "_state_plan", None)) is None:
                    self.graph.replay()
                else:
                    plan.replay(self.graph)
                scores = self._score(save)
                for s in self.slots:
                    s.length += 1
            if save:
                for j in range(self.width):
                    if active[j]:
                        recorded[j].append(scores[j : j + 1].clone())
            picks = r._pick(scores, fixed, None)
            self.tokens.copy_(picks)
            ids = picks.flatten().tolist()
            self.arrivals.append(perf_counter_ns())
            for j, t in enumerate(ids):
                if active[j]:
                    out[j].append(t)
                    if not fixed and t in (248044, 248046):
                        active[j] = False
            if not any(active):
                break
        return out, recorded

    @torch.inference_mode()
    def generate_queue(
        self,
        prompts,
        count,
        *,
        output_logits=False,
        prefill_ahead=0,
        first_tokens=None,
        token_stream=None,
        emit_groups=False,
        inspect_final=None,
        inspect_logits=None,
    ):
        """Greedy, natural EOS with one shared per-request output limit.

        Supply at least one prompt per slot. Each newly vacant slot takes
        the next prompt in input order. The two returned lists follow the
        original order, regardless of completion order. As for generate(),
        requesting logits retains all valid vocabulary rows on the device.
        events stores the admission slot, decode steps and perf_counter_ns
        times of admission, first token and last token for each request.
        With enable_compact_tail(), transitions records every change as
        [step, old width, new width, [[request index, source, destination], ...]].

        prefill_ahead > 0 prepares windows of that many prompts before
        their slots are needed, retaining up to one window of extra states.
        Each prompt owns its private cache. A first ID can arrive before
        slot admission (admit_ns), even on an earlier step (prepared_step).
        first_step still counts the decode step at slot assignment.
        With first_tokens, put (input index, first ID) into a SimpleQueue
        in prompt order as they reach the CPU. This includes immediate EOS.
        With emit_groups=True, deliver each prefill group immediately
        without waiting for all the other slots to be ready.
        With token_stream, send (input index, token ID, last) for every
        committed token to a separate SimpleQueue. last is true on EOS or
        the request limit, including an immediate stop. For prefill_ahead
        the first stream event waits for actual slot admission. The
        first_tokens channel can report the ID earlier. Use fresh queues
        for each call, drain concurrently, and discard partial responses
        on failure. No CUDA storage or callbacks cross this boundary.

        For validation without retaining the full vocabulary history, use
        inspect_logits(index, row) instead of output_logits=True. It receives
        an independent copy on the current stream, once per generated ID in
        each input's order. Logit lists in the return value stay empty. With
        prefill_ahead, the first row may precede the slot assignment. On any
        error the caller must discard partial observations.

        With either validation option, inspect_final(index, slot)
        observes the last valid state, before that slot can serve another
        request. Indices refer to the input list. Treat the slot as read-only.
        Hash or copy immediately, since storage is reused on return.
        """
        from queue import SimpleQueue

        from . import refill

        r = self.runner
        _available(r)
        self._check_columns()
        if (
            type(output_logits) is not bool
            or r.capacity != 2048
            or not isinstance(prompts, (list, tuple))
            or len(prompts) < self.width
        ):
            raise ValueError(
                "Use the 2048-slot cache, at least one prompt per slot and a Boolean logits flag"
            )
        if inspect_logits is not None and (
            output_logits or not callable(inspect_logits)
        ):
            raise ValueError("Use callable inspect_logits without output_logits")
        verify = output_logits or inspect_logits is not None
        if inspect_final is not None and (not verify or not callable(inspect_final)):
            raise ValueError("inspect_final needs logit verification and a callable")
        if type(prefill_ahead) is not int or not 0 <= prefill_ahead <= 256:
            raise ValueError("Use a prefill window of 0..256 requests")
        if first_tokens is not None and type(first_tokens) is not SimpleQueue:
            raise ValueError("Use queue.SimpleQueue for first-token notifications")
        if token_stream is not None and (
            type(token_stream) is not SimpleQueue or token_stream is first_tokens
        ):
            raise ValueError("Use a separate queue.SimpleQueue for the token stream")
        if type(emit_groups) is not bool or (
            emit_groups
            and (prefill_ahead or (first_tokens is None and token_stream is None))
        ):
            raise ValueError(
                "Group streaming requires a notification queue and no prefill window"
            )
        if prefill_ahead and self._prompt_projections is not None:
            raise ValueError("Use shared projections at ordinary FIFO admission time")
        if prefill_ahead and getattr(r, "_prefill_graphs", None):
            # A captured prefill can return views into the next replay's storage.
            raise ValueError("Clear prefill graphs before staging independent prompts")
        _check_prompts(prompts, len(prompts), count, r.device, r.capacity)
        self.events = []
        self.queue_steps = 0
        self.arrivals = []
        self.transitions = []
        r.busy = True
        try:
            return refill.run(
                self,
                prompts,
                count,
                verify,
                inspect_logits=inspect_logits,
                prefill_ahead=prefill_ahead,
                first_tokens=first_tokens,
                token_stream=token_stream,
                emit_groups=emit_groups,
                inspect_final=inspect_final,
            )
        finally:
            self._release()
