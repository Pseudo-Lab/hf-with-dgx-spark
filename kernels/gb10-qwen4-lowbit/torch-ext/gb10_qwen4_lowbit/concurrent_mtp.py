"""Fixed-cohort speculative decoding for independent Qwen4 prompts on GB10.

Only target argmax can commit an ID. Proposals, including the shared binary
vocabulary projection, are disposable. Partial acceptance rolls back QSA,
PLE and DeltaNet independently. No reference decoder runs in generate_queue.
"""

from copy import copy
from queue import SimpleQueue
from threading import get_ident

import torch

from . import (
    batch,
    draft,
    front,
    lexical,
    moe,
    prefill_group,
    signed,
    small,
    stream,
    target,
)
from .checks import _CAPTURING
from .qkv import Projection, joint


def _projection(runner, op, x):
    if x.size(0) == 32:
        if runner.rust_int8:
            (out,) = batch.int8_panel.project(runner.front, x, op)
            return out
        return torch.cat([target._attention(runner, op, part) for part in x.split(16)])
    return target._attention(runner, op, x)


def _query_and_gate(runner, op, y):
    if runner.rust_int8:
        if y.size(0) == 32:
            return batch.int8_panel.project(
                runner.front, y, op.in_proj_qkv, op.in_proj_z
            )
        if signed.supports(y):
            return signed.project(
                runner.front,
                y,
                runner.signed[op.in_proj_qkv.packed],
                runner.signed[op.in_proj_z.packed],
            )

    def project(values):
        if type(op.in_proj_z.packed) is Projection:
            return joint(values, op.in_proj_qkv.packed, op.in_proj_z.packed)
        return (
            target._linear(op.in_proj_qkv, values, runner.front),
            target._linear(op.in_proj_z, values, runner.front),
        )

    if y.size(0) == 32:
        lo, hi = y.split(16)
        a, b = project(lo)
        c, d = project(hi)
        return torch.cat((a, c)), torch.cat((b, d))
    return project(y)


def _wide_experts(runner, mlp, y, *, bf16_tiles=False):
    # Keep two independent 16-row router reductions. W3 shares up to 32
    # routes per expert job. The ordinary vectorized BF16 kernels need
    # 8 slots. Their 32-slot variants load each exponent panel only once.
    return torch.cat(
        moe.many(
            mlp,
            y.split(16),
            [slice(0, 1), slice(1, 2)],
            runner.tables,
            runner.front,
            runner.gate_kv,
            expert_tile=32 if runner.rust_int8 or bf16_tiles else 8,
        )
    )


def _verify(runner, slots, tokens, width, *, bf16_tiles=False):
    # Flatten only independent matrix products. Causal state and rollback
    # snapshots remain separate even for requests with identical prompts.
    undos = [[[] for _ in range(width - 1)] for _ in slots]
    pending = [[] for _ in slots]
    x = runner.text.embed_tokens(tokens)
    positions = []
    for slot, row in zip(slots, x.split(width), strict=True):
        pos = slot.position + torch.arange(width, device=x.device)
        pieces = [
            runner.text.rotary_emb(q, p.view(1, 1, 1))
            for q, p in zip(row.split(1), pos.split(1), strict=True)
        ]
        angles = tuple(torch.cat(v) for v in zip(*pieces, strict=True))
        positions.append((angles, pos, pos >> 2))
    x = x.repeat(1, 1, 4)
    wide = x.size(0) == 32
    mix = runner.front if wide or runner.rust_short_mixer else None
    for i, layer in enumerate(runner.text.layers):
        if i == 1:
            x = torch.cat(
                [
                    lexical.forward(slot, layer.ple, x0, t0, u)
                    for slot, x0, t0, u in zip(
                        slots, x.split(width), tokens.split(width), undos, strict=True
                    )
                ]
            )
        y, f = target._residual(
            runner.attention,
            layer.attn_hyper_connection,
            x,
            runner.tables,
            mixer_binding=mix,
        )
        if i in runner.prefixes:
            op = layer.self_attn
            q = (
                _projection(runner, op.q_proj, y)
                if wide
                else target._linear(op.q_proj, y, runner.front)
            )
            # Return the raw attention result, then apply one projection for all rows.
            rawrows = [
                target._indexed(slot, op, i, a, p, u, projected=(b,), unprojected=True)
                for slot, a, p, u, b in zip(
                    slots,
                    y.split(width),
                    positions,
                    undos,
                    q.split(width),
                    strict=True,
                )
            ]
            z = _projection(runner, op.o_proj, torch.cat(rawrows))
        else:
            op = layer.linear_attn
            q, g = _query_and_gate(runner, op, y)
            rawrows = [
                target._recurrent(
                    slot, op, i, a, u, j, projected=(b, c), unprojected=True
                )
                for slot, a, b, c, u, j in zip(
                    slots,
                    y.split(width),
                    q.split(width),
                    g.split(width),
                    undos,
                    pending,
                    strict=True,
                )
            ]
            z = _projection(runner, op.out_proj, torch.cat(rawrows))
        x = small.join(x, z, f)
        y, f = target._residual(
            runner.attention,
            layer.mlp_hyper_connection,
            x,
            runner.tables,
            mixer_binding=mix,
        )
        if wide:
            z = _wide_experts(runner, layer.mlp, y, bf16_tiles=bf16_tiles)
        else:
            z = moe.block(
                layer.mlp, y, runner.tables, runner.gate_kv, binding=runner.front
            )
        x = small.join(x, z, f)
    top, _ = target._residual(
        runner.attention,
        runner.text.hyper_connection_mixer,
        x,
        runner.tables,
        mixer_binding=mix,
    )
    full = (
        target.pairs.vocabulary(runner.front, runner.model.lm_head, [top])
        if wide
        else target._linear(runner.model.lm_head, top, runner.front)
    )
    for s in slots:
        s.position.add_(width)
    return full, x, undos, pending


class _Lane(draft.Predictor):
    def capture(self):
        # The cohort captures all lanes together, after construction.
        pass


class _Proposer:
    """Per-lane variable handoff into one fixed-depth proposal graph."""

    def __init__(self, group, work):
        self.tokens = group.tokens
        self.shared_qo = group.shared_qo
        self.shared_routes = group.shared_routes
        self.ps = group.predictors
        self.runner = group.runner
        self.block = group.block
        self.graphs = {}
        with torch.cuda.stream(work):
            self.handoffs = [
                self.inputs(d, 1, part)
                for d, part in zip(self.ps, group.parts, strict=True)
            ]
            for d, part, st in zip(self.ps, group.parts, self.handoffs, strict=True):
                for n in range(1, self.block + 1):
                    self.fill(d, n, part, st)
            self.body()
        self.runner.stream.wait_stream(work)
        for j, (d, part, st) in enumerate(
            zip(self.ps, group.parts, self.handoffs, strict=True)
        ):
            for n in range(1, self.block + 1):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=work):
                    self.fill(d, n, part, st)
                self.graphs[j, n] = g
        self.propose = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.propose, stream=work):
            self.body()
        self.runner.stream.wait_stream(work)

    def inputs(self, d, n, part):
        pos = d.position - n + d.positions[:n]
        token = d.tokens[:, :n]
        part[0, 0].copy_(token[0, -1])
        x, r, f, angles = d.context(d.h[:, :n], token, pos)
        return x, r, f, *angles, pos[-1:]

    def fill(self, d, n, part, st):
        for a, b in zip(st, self.inputs(d, n, part), strict=True):
            a.copy_(b)

    def _features(self, states):
        if not self.shared_qo:
            return [
                d._features(*state) for d, state in zip(self.ps, states, strict=True)
            ]
        layer = self.ps[0].l
        q = layer.q_proj.project_batch(torch.cat([s[0] for s in states]))
        cols = [
            d._attend(row, s[3], s[4])
            for d, s, row in zip(self.ps, states, q.split(1), strict=True)
        ]
        out = layer.o_proj.project_batch(torch.cat(cols))
        if self.shared_routes:
            # Only batch the row-independent MLP. Keep the learned residual
            # mixers on their exact single-position paths.
            parts = [
                d._before_mlp(row, s[1], s[2])
                for d, s, row in zip(self.ps, states, out.split(1), strict=True)
            ]
            y = self.ps[0].layer.mlp(
                torch.cat([z[0] for z in parts]), self.runner.tables
            )
            return [
                d._after_mlp(row, s[1], s[2])
                for d, s, row in zip(self.ps, parts, y.split(1), strict=True)
            ]
        return [
            d._after_attention(row, s[1], s[2])
            for d, s, row in zip(self.ps, states, out.split(1), strict=True)
        ]

    def body(self):
        states = [(a, b, c, (u, v), p) for a, b, c, u, v, p in self.handoffs]
        for i in range(1, self.block):
            z, features = zip(*self._features(states), strict=True)
            combined = torch.cat(z)
            scores = self.ps[0].head.project(combined)
            scores.index_fill_(1, self.ps[0].search_eos, -torch.inf)
            ids = draft.shortlist.select(self.runner, combined, scores, 1)
            self.tokens.view(-1, self.block)[:, i].copy_(ids.flatten())
            if i + 1 < self.block:
                nxt = []
                for f, token, d, state in zip(
                    features, ids.split(1), self.ps, states, strict=True
                ):
                    p = state[-1] + 1
                    nxt.append((*d.context(f, token, p), p))
                states = nxt

    def replay(self, take):
        for j, n in enumerate(take):
            self.graphs[j, n].replay()
        self.propose.replay()


def _available(r, n):
    if (
        r.closed
        or r.busy
        or get_ident() != r.owner
        or r.stream != torch.cuda.current_stream(r.device)
        or not r._ready()
    ):
        raise RuntimeError("Use an active, idle, single-owner stream")
    p = r.predictor
    if not (
        type(n) is int
        and n in (4, 8)
        and type(p) in (draft.Predictor, draft.Adaptive)
        and type(p.depth) is int
        and (
            (
                type(p) is draft.Predictor
                and (p.depth in (1, 2, 3) if n == 4 else p.depth in (1, 3))
            )
            or (type(p) is draft.Adaptive and n == 4 and p.depth == 7)
        )
        and p.width == p.depth + 1
        and type(p.layer.mlp) is draft._DraftExperts
        and getattr(p.head, "rows", None) == 248320
        and getattr(p.head, "group", None) == 256
        and getattr(p.head, "single_row", None) is False
        and r.front is not None
        and r.capacity in (2048, 4096)
        and not r.cpu
        and not r.rust_striped_k
        and r._expert_rows is None
        and not r._prefill_graphs
        and not r.rust_dual_attn
        and not r.rust_byte_attn
        and not r._only_ids
    ):
        raise ValueError(
            "Use four slots with packed MTP1/2/3/7 or eight with MTP1/3, a full binary draft head and ordinary 2048- or 4096-position caches"
        )


def _layout(r):
    from . import trellis
    from .exponent import Exponents
    from .symmetric import Symmetric

    if not batch._expert_layout(r):
        raise ValueError("Unexpected expert format")
    packed = [
        w
        for layer in r.text.layers
        for w in (layer.mlp.experts.up, layer.mlp.experts.down)
    ]
    first = r.text.layers[0].linear_attn.in_proj_qkv.packed
    if (
        r.rust_int8
        and type(first) is Symmetric
        and all(
            type(w) is trellis.Expert and w.bits == 3 and getattr(w, "rust_w3", False)
            for w in packed
        )
    ):
        return True
    if not r.rust_int8 and all(type(w) is Exponents for w in packed):
        return False
    raise ValueError(
        "Expected CUDA Rust cyclic W3 with INT8 attention or native BF16 expert exponents"
    )


def _compare(slot, runner, cache):
    if (
        slot.length != runner.length
        or slot.position.item() != runner.length
        or runner.position.item() != runner.length
    ):
        raise RuntimeError("Independent cursor mismatch")
    for (name, got, _), (key, want, _) in zip(
        slot._views(cache), runner._views(cache), strict=True
    ):
        if name != key:
            raise RuntimeError("Unexpected cache order")
        stream._check(got, want, name)


def _choose(scores, eos):
    # Keep raw logits available to observers, including the EOS columns.
    if eos is not None:
        scores = scores.index_fill(-1, eos, -torch.inf)
    return scores.argmax(-1)


class Cohort:
    """Single-owner decoding without refills. All prompts start together."""

    bf16_tiles = _captured_bf16_tiles = False
    window_limit = _captured_limit = 0
    _prompt_plan = None

    @torch.inference_mode()
    def __init__(
        self,
        runner,
        width,
        *,
        shared_qo=False,
        shared_routes=False,
        fixed=False,
        prefill_interval=0,
        bf16_tiles=False,
        window_limit=0,
    ):
        _available(runner, width)
        if type(fixed) is not bool:
            raise ValueError("Use a boolean fixed-length flag")
        if (
            type(prefill_interval) is not int
            or prefill_interval not in (0, 5, 10, 20)
            or (prefill_interval and width != 8)
        ):
            raise ValueError(
                "Use 0, or an interval of 5, 10 or 20 layers at width eight"
            )
        self.prefill_interval = self._captured_interval = prefill_interval
        self._prefix = None
        self.prefix_steps = 0
        self.fixed = self._captured_fixed = fixed
        w3 = _layout(runner)
        self.runner = runner
        self.width = self._captured_width = width
        self._draft = p = runner.predictor
        if type(shared_qo) is not bool or (
            shared_qo
            and not all(
                callable(getattr(x, "project_batch", None))
                for x in (p.l.q_proj, p.l.o_proj)
            )
        ):
            raise ValueError(
                "Shared draft Q and O need the batched binary draft package"
            )
        experts = p.layer.mlp.experts
        if type(shared_routes) is not bool or (
            shared_routes
            and (
                not shared_qo
                or not all(
                    callable(getattr(x, "project_routes", None))
                    for x in (experts.up, experts.down)
                )
            )
        ):
            raise ValueError(
                "Shared MTP routes need shared_qo and batched expert projections"
            )
        self.shared_qo = shared_qo
        self.shared_routes = shared_routes
        self.block = p.depth + 1
        if (
            type(window_limit) is not int
            or window_limit not in (0, 8, 12, 16)
            or (window_limit and self.block not in (4, 8))
        ):
            raise ValueError(
                "Use a pending window limit of 8, 12 or 16 with MTP3 or MTP7"
            )
        self.window_limit = self._captured_limit = window_limit
        self.events = []
        self.commits = []
        seeds = [
            (torch.arange(16 + j, device=runner.device) * 17 + 125 + j * 613).view(
                1, -1
            )
            for j in range(width)
        ]
        wide = self.width * self.block == 32
        if type(bf16_tiles) is not bool or (
            bf16_tiles
            and (
                not wide
                or w3
                or not all(
                    w.vectorized and w.paired
                    for layer in runner.text.layers
                    for w in (layer.mlp.experts.up, layer.mlp.experts.down)
                )
            )
        ):
            raise ValueError(
                "Use BF16 tiles on paired vector experts with four MTP7 or eight MTP3 requests"
            )
        if bf16_tiles and not front._check_tiles(runner.front, runner.device, False):
            raise RuntimeError("Invalid 32-slot routing")
        self.bf16_tiles = self._captured_bf16_tiles = bf16_tiles
        runner.busy = True
        try:
            with (
                front.w3_routes(w3),
                front.w3_vectors(w3),
                front.w3_tile_vectors(w3 and wide),
                front.paired_panel(w3 and wide, mixed=w3 and wide),
                runner.attention.rust_window() as windows,
            ):
                self._make(
                    runner,
                    width,
                    self.block,
                    seeds,
                    draft.Proposal(p.mt, p.head, p.depth),
                )
            self.windows = dict(windows)
            self._preflight(seeds)
            if prefill_interval:
                self._prefix = self._make_prefix(runner, w3, seeds)
        finally:
            runner.busy = False

    def _make(self, runner, n, b, seeds, policy):
        self.slots = []
        self.predictors = []
        self.tokens = torch.ones(n * b, 1, device=runner.device, dtype=torch.long)
        self.parts = self.tokens.split(b)
        for seed in seeds:
            slot = batch._Slot(runner, runner.position.clone(), seed)
            for k in (
                "text",
                "model",
                "attention",
                "front",
                "coeff",
                "tables",
                "delta",
                "gate_kv",
                "capacity",
                "stream",
                "device",
                "rust_ple",
                "eos",
            ):
                setattr(slot, k, getattr(runner, k))
            if self.window_limit:
                # Each slot owns the factors of all its DeltaNet layers. The
                # optional leading group uses these same objects and cursors.
                states = [slot.private.get_recurrent_state(i) for i in runner.coeff]
                slot._window_buffer = runner.attention.window.verify._Pending(
                    states, b, self.window_limit
                )
            self.slots.append(slot)
            self.predictors.append(_Lane(slot, policy))
        self._capture(runner, n, b)

    def _capture(self, runner, n, b):
        work = torch.cuda.Stream(device=runner.device)
        work.wait_stream(runner.stream)

        def make():
            return _verify(
                runner,
                self.slots,
                self.tokens,
                b,
                bf16_tiles=self.bf16_tiles and n * b == 32,
            )

        with torch.cuda.stream(work):
            for _ in range(2):
                _, _, u, q = make()
                for slot, a, p in zip(self.slots, u, q, strict=True):
                    target._commit(slot, a, p, b, 1)
            del u, q
        runner.stream.wait_stream(work)
        self.graph = torch.cuda.CUDAGraph()
        mark = _CAPTURING.set(True)
        try:
            with torch.cuda.graph(self.graph, stream=work):
                self.logits, self.features, self.u, self.p = make()
                self.choices = _choose(
                    self.logits.view(n, b, -1), runner.eos if self.fixed else None
                )
            self.back = {}
            for j in range(n):
                for t in range(1, b + 1):
                    if t == b and (b == 2 or self.window_limit):
                        continue
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=work):
                        target._commit(self.slots[j], self.u[j], self.p[j], b, t)
                    self.back[j, t] = graph
        finally:
            _CAPTURING.reset(mark)
        runner.stream.wait_stream(work)
        self.proposer = _Proposer(self, work)
        if self.shared_routes:
            states = []
            for d, part in zip(self.predictors, self.parts, strict=True):
                # Build distinct synthetic hidden states and routes, then
                # compare the full mixer output and next MTP hidden state.
                offset = len(states) * 47
                h = d.h[:, :1]
                h.copy_(
                    (
                        (torch.arange(h.numel(), device=h.device) + offset) % 101 - 50
                    ).view_as(h)
                )
                d.tokens[:, 0].fill_(offset + 5)
                a, c, l, u, v, pos = self.proposer.inputs(d, 1, part)
                states.append((a, c, l, (u, v), pos))
            for d, st, (m, h) in zip(
                self.predictors, states, self.proposer._features(states), strict=True
            ):
                ref, ref_h = d._features(*st)
                stream._check(m, ref, "MTP mixer")
                stream._check(h, ref_h, "MTP hidden")

    def _make_prefix(self, runner, w3, seeds):
        # Use the very same slot caches, proposal cursors and token
        # storage. Only the launch geometry and scratch buffers differ.
        sub = copy(self)
        sub.width = sub._captured_width = 4
        sub.prefill_interval = sub._captured_interval = 0
        sub.slots = self.slots[:4]
        sub.predictors = self.predictors[:4]
        sub.tokens = self.tokens[: 4 * self.block]
        sub.parts = sub.tokens.split(self.block)
        sub.commits, sub.events = [], []
        with (
            front.w3_routes(w3),
            front.w3_vectors(w3),
            front.w3_tile_vectors(False),
            front.paired_panel(False),
            runner.attention.rust_window() as windows,
        ):
            sub._capture(runner, 4, self.block)
        sub.windows = dict(windows)
        sub._preflight(seeds[:4])
        return sub

    @torch.inference_mode()
    def set_prefill_group(
        self, width=4, *, projections=None, coefficients=None, max_length=128
    ):
        """Select the initial prompt grouping for eight MTP3 requests.

        Keep four prompts by default. Width eight shares expert reads across
        both waves. 'cut' (W3) and 'bf16-cut' (lossless) also share retained
        projections. 'chunk' (W3) and 'bf16-chunk' add grouped DeltaNet
        updates when all four or eight requests in a wave have one or two
        chunks in common. 'ragged' and 'bf16-ragged' additionally pack
        mixed one- and two-chunk prompts in a shared scan. 'flat' and
        'bf16-flat' write only live scan outputs and check the first
        chunk for finite data before skipping zero products. Each request
        keeps its own state. Outside 33..max_length, use ordinary
        groups of four. Disable prefix interleaving.

        For the eight-way expert schedule without shared dense projections,
        max_length=256 also qualifies the 2,048-row boundary before use.
        The default remains 128 for all policies.

        Only the two flat modes accept a coefficient selection. 'gate'
        fuses the two matrix multiplies, 'rates' also looks up the pointwise
        result and 'decay' uses a compact table with a linear upper tail.

        Qualify the new schedule with synthetic prompts before installing it.
        Reuse the existing verifier graph and individual slot state.
        """
        r = self.runner
        _available(r, self.width)
        if (
            type(width) is not int
            or width not in (4, 8)
            or self.width != 8
            or self._captured_width != 8
            or self.block != 4
            or r.predictor is not self._draft
            or self._draft.width != 4
            or self._draft.taps
            or r.capacity != 2048
            or self._prefix is not None
            or self._captured_interval
        ):
            raise ValueError(
                "Use four or eight prompts in an eight-slot MTP3 cohort without interleaving"
            )
        if type(max_length) is not int or max_length not in (128, 256):
            raise ValueError("Expected a maximum prompt length of 128 or 256")
        if max_length == 256 and (width != 8 or projections is not None):
            raise ValueError("Use 256 only with width eight and separate projections")
        if coefficients is not None and (
            type(coefficients) is not str
            or coefficients not in ("gate", "rates", "decay")
            or type(projections) is not str
            or projections not in ("flat", "bf16-flat")
        ):
            raise ValueError("Use gate, rates or decay with a flat prompt group")
        if projections is None and width == 4:
            self._prompt_plan = None
            return self
        w3 = _layout(r)
        if projections is not None and (
            type(projections) is not str
            or projections
            not in (
                ("cut", "chunk", "ragged", "flat")
                if w3
                else ("bf16-cut", "bf16-chunk", "bf16-ragged", "bf16-flat")
            )
        ):
            raise ValueError(
                "Use cut, chunk, ragged or flat for W3, with the bf16- prefix for lossless"
            )
        from .prefill_join import Projections

        op = None
        if projections is not None:
            op = Projections(
                r,
                cuts=True,
                exact=not w3,
                chunks=projections.endswith(("chunk", "ragged", "flat")),
                ragged=projections.endswith(("ragged", "flat")),
                flat=projections.endswith("flat"),
                coefficients=coefficients,
                _cohort_draft=self._draft,
            )
        plan = (width, op, max_length)
        lengths_to_check = (
            (33, 34, 39, 40, 45, 57, 63, 64),
            (65, 66, 95, 96, 97, 108, 120, 128),
            (33, 65, 64, 96, 97, 117, 53, 128),
        )
        if max_length == 256:
            lengths_to_check += ((33, 127, 128, 129, 151, 192, 255, 256), (256,) * 8)
        r.busy = True
        try:
            for lengths in lengths_to_check:
                seeds = [
                    (torch.arange(n, device=r.device) * 17 + 125 + j * 613).view(1, -1)
                    for j, n in enumerate(lengths)
                ]
                self._check_inputs(seeds, self._joined_prompts(seeds, plan))
        finally:
            r.busy = False
        self._prompt_plan = plan
        return self

    def _joined_prompts(self, prompts, plan):
        width, op, _ = plan
        for start in range(0, 8, width):
            for row in prefill_group.packed(
                self.runner,
                prompts[start : start + width],
                retain_hidden=True,
                projections=op,
            ):
                yield row, row.hidden

    def _prefill(self, prompts, *, before_layer=None):
        lengths = [x.size(1) for x in prompts]
        if (
            self._prompt_plan is not None
            and before_layer is None
            and len(lengths) == 8
            and all(33 <= n <= self._prompt_plan[2] for n in lengths)
        ):
            yield from self._joined_prompts(prompts, self._prompt_plan)
            return
        groups = tuple(prefill_group.spans(lengths, 4))
        for a, b in groups:
            if b == a + 1:
                yield self.runner._inputs(prompts[a])
            else:
                for row in prefill_group.packed(
                    self.runner,
                    prompts[a:b],
                    retain_hidden=True,
                    before_layer=before_layer
                    if groups == ((0, 4), (4, 8)) and a == 4
                    else None,
                ):
                    yield row, row.hidden

    def _commit(self, j, take):
        # With deferred factors even a full take requires only a
        # length change. Partial takes still roll back QSA, PLE and Conv.
        if take != self.block or (self.block != 2 and not self.window_limit):
            self.back[j, take].replay()
        if self.window_limit:
            self.slots[j]._window_buffer.accept(take)
        self.slots[j].length += take

    def _check_inputs(self, seeds, rows):
        r = self.runner
        caches = []
        for slot, ids, (row, hidden) in zip(self.slots, seeds, rows, strict=True):
            ref, h = r._inputs(ids)
            stream._check(hidden, h, "prefill hidden")
            stream._check(row.logits, ref.logits, "prefill scores")
            r._load(ref.cache, ids.size(1))
            slot._load(row.cache, ids.size(1))
            _compare(slot, r, ref.cache)
            caches.append(ref.cache)
        return caches

    def _preflight(self, seeds):
        # Compare private prefill plus every legal take, including mixed
        # partial commits. Synthetic prefixes cover all four QSA phases.
        # Only capture or a change of prefill plan runs these comparisons.
        r, b = self.runner, self.block
        caches = self._check_inputs(seeds, self._prefill(seeds))
        probe = (
            torch.arange(self.tokens.numel(), device=r.device).view_as(self.tokens) * 97
            + 711
        )
        self.tokens.copy_(probe)
        for step in range(b):
            for slot, ids, cache in zip(self.slots, seeds, caches, strict=True):
                slot._load(cache, ids.size(1))
            self.graph.replay()
            for j, (slot, ids, cache, tokens) in enumerate(
                zip(self.slots, seeds, caches, self.parts, strict=True)
            ):
                take = 1 + (step + j) % b
                self._commit(j, take)
                if self.window_limit:
                    slot._window_buffer.finish()
                r._load(cache, ids.size(1))
                for i, token in enumerate(tokens[:take].split(1)):
                    scores = r._step(token)
                    k = j * b + i
                    stream._check(self.logits[k : k + 1], scores, "independent scores")
                    stream._check(
                        self.choices[j : j + 1, i : i + 1],
                        r._pick(scores.clone(), self.fixed, None),
                        "independent choices",
                    )
                _compare(slot, r, cache)

    @torch.inference_mode()
    def generate_queue(
        self,
        prompts,
        count,
        *,
        token_stream=None,
        emit_groups=False,
        output_logits=False,
        inspect_logits=None,
        inspect_final=None,
    ):
        """Return greedy IDs and optional score histories, in prompt order.

        Exactly one prompt per slot. Stop at the first EOS or the shared
        output limit. Construct with fixed=True to suppress EOS and always
        reach the limit. Observers still get raw logits in both modes.
        Use a fresh SimpleQueue for (index, ID, last) events.
        emit_groups sends the first IDs as soon as each prefill group is
        available. On failure discard all partial results. inspect_logits
        observes a detached copy per committed ID. As with Batch, inspect_final
        receives a read-only slot, valid only for the duration of that call.

        events counts committed token positions starting at zero. commits
        lists the number committed per verifier replay per slot. For
        prefix_steps replays the last four slots are still prefilling.
        Inactive and finished slots have a zero. The first prefill ID
        is outside this count.
        """
        r = self.runner
        _available(r, self.width)
        if (
            self.width != self._captured_width
            or self.fixed is not self._captured_fixed
            or self.bf16_tiles is not self._captured_bf16_tiles
            or self.window_limit != self._captured_limit
            or self.prefill_interval != self._captured_interval
            or bool(self._prefix) != bool(self._captured_interval)
            or self._draft is not r.predictor
            or self.block != self._draft.width
        ):
            raise RuntimeError("Cohort changed after capture")
        if (
            type(output_logits) is not bool
            or type(emit_groups) is not bool
            or (token_stream is not None and type(token_stream) is not SimpleQueue)
            or (emit_groups and token_stream is None)
        ):
            raise ValueError("Use Boolean flags and a SimpleQueue for streaming")
        if inspect_logits is not None and (
            output_logits or not callable(inspect_logits)
        ):
            raise ValueError("Use callable inspect_logits without output_logits")
        if inspect_final is not None and (
            not callable(inspect_final)
            or (not output_logits and inspect_logits is None)
        ):
            raise ValueError("inspect_final needs logit verification and a callable")
        # Even the last speculative verifier writes all b positions. No
        # verifier is launched if the first output always ends a request.
        extra = 0 if type(count) is int and count == 1 else self.block - 1
        batch._check_prompts(prompts, self.width, count, r.device, r.capacity - extra)
        r.busy = True
        try:
            return self._run(
                prompts,
                count,
                token_stream,
                emit_groups,
                output_logits,
                inspect_logits,
                inspect_final,
            )
        finally:
            r.busy = False

    def _run(self, prompts, count, sink, emit_groups, save, observe, final):
        n, b = self.width, self.block
        ids = [[] for _ in prompts]
        saved = [[] for _ in prompts]
        done = set()
        take = [1] * n
        self.commits = []
        self.events = []
        self.prefix_steps = 0

        def commit(j, picks, scores):
            ids[j].extend(picks)
            stop = (not self.fixed and picks[-1] in stream._EOS) or len(ids[j]) == count
            if sink is not None and (emit_groups or len(ids[j]) > 1):
                for k, t in enumerate(picks):
                    sink.put((j, t, stop and k + 1 == len(picks)))
            if save or observe is not None:
                for score in scores.split(1):
                    if save:
                        saved[j].append(score.clone())
                    else:
                        observe(j, score.clone())
            if stop:
                done.add(j)
                if self.window_limit:
                    self.slots[j]._window_buffer.finish()
                if final is not None:
                    final(j, self.slots[j])
                # Further replays need a safe cursor even if this lane
                # ended on the capacity boundary. Only dead rows move.
                if self.slots[j].length > self.runner.capacity - b:
                    self.slots[j].position.fill_(self.runner.capacity - b)

        def advance(agent):
            width = agent.width
            if all(j in done for j in range(width)):
                return
            agent.proposer.replay(take[:width])
            agent.graph.replay()
            data = (
                torch.cat((agent.tokens.view(width, b)[:, 1:], agent.choices), dim=1)
                .cpu()
                .tolist()
            )
            counts = [0] * n
            for j, (s, d, row) in enumerate(
                zip(agent.slots, agent.predictors, data, strict=True)
            ):
                if j in done:
                    s.position.sub_(b)
                    continue
                choices = row[b - 1 :]
                used = min(
                    count - len(ids[j]),
                    stream.accepted(row[: b - 1], choices, agent.fixed),
                )
                take[j] = counts[j] = used
                agent._commit(j, used)
                group = slice(j * b, j * b + used)
                d.remember(agent.features[group], agent.choices[j], used)
                commit(j, choices[:used], agent.logits[group])
            self.commits.append(counts)
            if width < n:
                self.prefix_steps += 1

        # Never stream a speculative chunk before its first ID. In
        # delayed-output mode use the normal all-slots barrier.
        def load():
            if self._prefix is None or (sink is not None and not emit_groups):
                yield from self._prefill(prompts)
                return

            def before_layer(i):
                if i % self.prefill_interval == 0:
                    advance(self._prefix)

            yield from self._prefill(prompts, before_layer=before_layer)

        for j, (p, s, d, (out, h)) in enumerate(
            zip(
                prompts,
                self.slots,
                self.predictors,
                load(),
                strict=True,
            )
        ):
            first = _choose(out.logits[:, -1], self.runner.eos if self.fixed else None)
            s._load(out.cache, p.size(1))
            if self.window_limit:
                # A previous observer might have raised mid-generation.
                s._window_buffer.reset()
            d.prime(h, p)
            d.tokens[:, :1].copy_(first)
            commit(j, [int(first.item())], out.logits)
            del out, h
        if sink is not None and not emit_groups:
            for j, tokens in enumerate(ids):
                sink.put((j, tokens[0], j in done))

        while len(done) < n:
            advance(self)
        self.events = [
            {"slot": j, "first_step": 0, "last_step": len(out) - 1}
            for j, out in enumerate(ids)
        ]
        return ids, saved
