"""Qwen4 MoE for a small number of independently routed decode positions.

Retain the BF16 activation boundaries from the original shared and eight
selected experts, including their accumulation order and tied route indices.
The verification dimension never participates in a reduction.
"""

import torch
import triton
import triton.language as tl

from . import kernels, rounding, route, shared_down, small
from .kernels import _halves


@triton.jit
def _front(X, Gate, Up, Router, Act, Y, P, D: tl.constexpr, INDEX: tl.constexpr):
    # Two output rows per warp. Gate and Up share a 512-row boundary.
    tile = tl.program_id(0)
    r = tile * 2 + tl.arange(0, 2)
    if INDEX == 2:
        row = tl.where(tile < 512, r % 512, r - 1024)
    else:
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
                result += (rounding.strided8(a, x, parts[j], 2, 32),)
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
            tl.store(P + j * (640 if INDEX == 2 else 128 if INDEX else 256) + row, y)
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
        values = rounding.adjacent16(weights, x, R)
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
def _idle(Live, request):
    # Arithmetic right shift keeps bit 63 accessible even for negative masks.
    return ((tl.load(Live) >> request.to(tl.int64)) & 1) == 0


@triton.jit
def _activate(Z, Silu, Y, Live=None, VECTORS: tl.constexpr = False):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    if Live is not None:  # noqa: SIM102 - specialize away the pointer before loading
        if _idle(Live, tl.program_id(0) // 32):
            # Unused lanes of a partly filled MMA may read index zero.
            # Initialize the row even when the first request is idle.
            tl.store(Y + i, 0.0)
            return
    gate_pos = (i // 512) * 1024 + i % 512
    code = tl.load(Z + gate_pos).to(tl.uint16, bitcast=True).to(tl.int32)
    silu = tl.load(Silu + code).to(tl.float32)
    up = tl.load(Z + gate_pos + 512).to(tl.float32)
    # Exchange the two axes of each 4x4 tile of BF16 pairs. This is
    # the same involution as gather_vectors on the input side.
    if VECTORS:
        i = (i // 32) * 32 + ((i % 8) // 2) * 8 + ((i % 32) // 8) * 2 + i % 2
    tl.store(Y + i, silu * up)


@triton.jit
def _term(Y, G, i: tl.constexpr, col):
    y = tl.load(Y + i * 2048 + col).to(tl.float32)
    g = tl.load(G + i).to(tl.float32)
    return (y * g).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _combine(Y, G, Shared, Weight, Table, Out, Live=None):
    batch = tl.program_id(1)
    col = tl.program_id(0) * 128 + tl.arange(0, 128)
    if Live is not None:  # noqa: SIM102 - specialize away the pointer before loading
        if _idle(Live, batch):
            # No expert job wrote this row. Do not read it.
            tl.store(Out + batch * 2048 + col, 0.0)
            return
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


def projections(op, x, ranked=False, packed=None):
    if packed is not None:
        weights = packed[op]
        if weights.tail != (640 if ranked else 128):
            raise ValueError("Wrong attention index width")
        return weights.project(x.view(-1, 2048), None)
    # The index query is only necessary for more than 512 groups.
    # The key is retained in the cache at every context length.
    n = x.size(0)
    kv = x.new_empty((n, 1024))
    ix = x.new_empty((n, 640 if ranked else 128))
    _front[(832 if ranked else 576,)](
        x,
        op.k_proj.weight,
        op.v_proj.weight,
        op.indexer.index_qk_proj.weight[0 if ranked else 512 :],
        None,
        kv,
        ix,
        n,
        2 if ranked else 1,
        num_warps=1,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return kv, ix


def _prepare(op, x, tables, packed=None):
    n = x.size(0)
    flat = x.view(n, 2048)
    silu = tables[0]
    if packed is None:
        shared, logits = front(flat, op.shared_expert, op.gate, silu)
    else:
        shared, logits = packed[op].project(flat, silu)
    w = op.shared_expert.down_proj.weight
    values = (
        down(shared, w)
        if packed is None
        else shared_down.project(packed[op].binding, shared, w)
    )
    weights = small.shared(flat, op.shared_expert_gate.weight)
    gates, labels = route.select(
        torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
    )
    return values, weights, gates, labels


def _vector_pair(op, n, *, tile=8):
    from . import front as rust
    from . import trellis

    return (
        (tile == 8 and 2 <= n <= 16 and rust._W3_VECTORS.get())
        or (
            tile == 32
            and (17 <= n <= 128 or n in (256, 512, 1024))
            and rust._W3_TILE_VECTORS.get()
        )
    ) and all(
        type(w) is trellis.Expert
        and w.bits == 3
        and getattr(w, "rust_w3", False) is True
        for w in (op.experts.up, op.experts.down)
    )


def _jobs(binding, op, x, labels):
    from . import front as rust

    if _vector_pair(op, x.size(0)):
        return rust._gather(binding, labels, activation=x.view(x.size(0), 2048))
    return rust._gather(binding, labels), None


def block(op, x, tables, packed=None, *, binding=None):
    parts = _prepare(op, x, tables, packed)
    if getattr(op.experts.up, "progressive_prefix", False):
        return _finish(op, x, tables, *parts, None, lane_binding=binding)
    if binding is not None:
        # One expert can occur at all 16 positions. Keep eight per job.
        mapped, vectors = _jobs(binding, op, x, parts[-1])
    else:
        mapped = kernels.fragments.coalesce(parts[-1]) if x.size(0) > 1 else None
        vectors = None
    return _finish(op, x, tables, *parts, mapped, vectors=vectors)


def independent(op, rows, tables, binding, packed=None):
    # Up to eight requests already fit in one part. Retain the Rust
    # binding in that case only for the opted-in vector gather.
    if len(rows) == 1 and binding is not None and _vector_pair(op, rows[0].size(0)):
        return [block(op, rows[0], tables, packed, binding=binding)]
    if len(rows) == 1 or binding is None:
        return [block(op, x, tables, packed) for x in rows]

    # No cross-request reduction. Only the shared weight read is combined.
    inputs = torch.cat(rows)
    parts = _prepare(op, inputs, tables, packed)
    mapped, vectors = _jobs(binding, op, inputs, parts[-1])
    out = _finish(op, inputs, tables, *parts, mapped, vectors=vectors)
    return out.chunk(len(rows))


def many(
    op,
    rows,
    stripes,
    tables,
    binding,
    packed=None,
    live=None,
    *,
    expert_tile=8,
    compact_jobs=False,
    linked_shared=False,
):
    """Share experts across 17..128 requests or a linked 256-, 512- or 1024-row verifier.

    Keep each router and shared expert at its original width unless the
    linked verifier explicitly opts into the full shared projection.
    Flatten the resulting label lists in request order. Only the reads
    of an expert's weights are shared across stripes, never the sums.
    """
    from . import front as rust

    if linked_shared:
        from . import shared_panel

        if (
            live is not None
            or len(rows) not in (2, 4, 8, 16, 32, 64)
            or any(r.shape != (16, 1, 2048) for r in rows)
            or tuple(stripes) != tuple(slice(j, j + 1) for j in range(len(rows)))
        ):
            raise ValueError("Expected consecutive full verifier tiles")
        inputs = torch.cat(rows)
        if len(rows) in (16, 32, 64):
            fast = [
                shared_panel.prepare(op, t, tables, packed)
                for t in inputs.view(-1, 2048).split(128)
            ]
            parts = [torch.cat(col) for col in zip(*fast, strict=True)]
        else:
            parts = shared_panel.prepare(op, inputs.view(-1, 2048), tables, packed)
    else:
        pieces = [torch.cat(rows[span]) for span in stripes]
        routed = [_prepare(op, group, tables, packed) for group in pieces]
        parts = [torch.cat(col) for col in zip(*routed, strict=True)]
        inputs = torch.cat(pieces)
    if compact_jobs and len(inputs) >= 256 and rust._RANKED_JOBS.get():
        from . import ranked_routes

        if expert_tile != 32 or live is not None or not linked_shared:
            raise ValueError("Ranked jobs require the unmasked linked 32-slot planner")
        width = rust._JOB_WIDTH.get()
        packed = _vector_pair(op, len(inputs), tile=32)
        if rust._BF16_JOB_VECTORS.get():
            from . import exponent

            if not all(
                type(w) is exponent.Exponents and w._family == "exp"
                for w in (op.experts.up, op.experts.down)
            ):
                raise ValueError("Vector BF16 jobs require unpaired lossless experts")
            packed = True
        if width == 64:
            from . import exponent

            if not (packed and rust._W3_COLUMNS.get() is not None) and not all(
                type(w) is exponent.Exponents and w._family == "exp"
                for w in (op.experts.up, op.experts.down)
            ):
                raise ValueError(
                    "64-slot verification requires unpaired BF16 or column-first W3 experts"
                )
        mapped, vectors = ranked_routes._project(
            binding,
            parts[-1],
            inputs.view(len(inputs), 2048) if packed else None,
            expert_major=rust._EXPERT_MAJOR.get(),
            width=width,
        )
        return _finish(op, inputs, tables, *parts, mapped, vectors=vectors).split(
            [x.size(0) for x in rows]
        )
    if _vector_pair(op, len(inputs), tile=expert_tile):
        mapped, vectors = rust._gather(
            binding,
            parts[-1],
            live,
            tile=expert_tile,
            activation=inputs.view(len(inputs), 2048),
        )
    else:
        mapped = rust._gather(binding, parts[-1], live, tile=expert_tile)
        vectors = None
    if compact_jobs:
        mapped = rust._compact(binding, mapped)
    out = _finish(op, inputs, tables, *parts, mapped, live=live, vectors=vectors)
    return out.split([x.size(0) for x in rows])


def _finish(
    op,
    x,
    tables,
    values,
    weights,
    gates,
    labels,
    mapped,
    *,
    proposal=False,
    live=None,
    vectors=None,
    lane_binding=None,
):
    n = x.size(0)
    silu, sigmoid, _ = tables
    flat = x.view(n, 2048)

    prefix = getattr(op.experts.up, "progressive_prefix", False) or getattr(
        op.experts.down, "progressive_prefix", False
    )
    panel = None
    if prefix:
        from . import nested

        if (
            proposal
            or live is not None
            or mapped is not None
            or vectors is not None
            or type(op.experts.up) is not nested.Expert
            or type(op.experts.down) is not nested.Expert
            or op.experts.up.pairs is not op.experts.down.pairs
            or op.experts.up.walsh is not op.experts.down.walsh
        ):
            raise ValueError("Use paired nested experts with direct serial routes")
        if (
            type(op.experts.up.stream) is not bool
            or op.experts.up.stream is not op.experts.down.stream
        ):
            raise ValueError("Mismatched expert streaming")
        up, down = op.experts.up, op.experts.down
        if (
            type(up.panel) is not bool
            or up.panel is not down.panel
            or (up.panel and up.stream)
        ):
            raise ValueError("Mismatched verification panels")
        if n > 1 and nested.lane_tables._selected(up, down, n):
            panel, vectors = nested.lane_tables._panel(
                lane_binding, flat, labels, up.view(), down.view()
            )

    def project(value, w):
        if panel is not None:
            return panel(value, w is op.experts.up)
        if prefix:
            # The captured decoder bypasses the prompt's PackedExperts.forward.
            # Streaming changes the load instructions, never the route order.
            if w.stream:
                return w.view().project(value, labels, stream=True)
            return w.view().project(value, labels)
        if vectors is not None:
            from . import exponent, w3

            if type(w) is exponent.Exponents:
                return w.project(value, labels, mapped=mapped, vector_input=True)
            return w3.project(value, w, labels, mapped, vectors=True)
        if proposal:
            if n > 1:
                return w.project_routes(value, labels)
            return w(value, labels)
        if w.bits == 11 or type(w) is kernels.mixed.Expert:
            return w.project(value, labels, mapped=mapped)
        if getattr(w, "microscale", False):
            from . import microscale

            return microscale.project(value, w, labels, mapped=mapped)
        if getattr(w, "scheme", None) is not None:
            from . import hproj

            return hproj.project(value, w, labels, mapped=mapped)
        fmt = kernels.loss_frag if w.bits == 12 else kernels.fragments
        return fmt.project(value, w, labels, mapped=mapped)

    policy = None
    if (
        vectors is not None
        and 2 <= n <= 16
        and not prefix
        and not proposal
        and live is None
    ):
        from . import front as rust

        policy = rust._W3_GATE.get()
    if policy is not None and _vector_pair(op, n):
        from . import w3

        mid = w3._gated(vectors, op.experts.up, labels, mapped, silu, policy)
    else:
        z = project(flat if vectors is None else vectors, op.experts.up)
        mid = x.new_empty((n * 8, 512))
        _activate[(n * 32,)](
            z, silu, mid, live, VECTORS=vectors is not None, num_warps=1
        )
    experts = project(mid, op.experts.down)
    output = torch.empty_like(x)
    _combine[(16, n)](
        experts,
        gates,
        values,
        weights,
        sigmoid,
        output,
        live,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return output
