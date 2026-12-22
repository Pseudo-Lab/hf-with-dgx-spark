"""Private serial GB10 target with optional exact greedy block verification."""

from contextlib import ExitStack

import torch

from . import dense, front, hc_tail, ple_panel, target
from .decoder import Decoder
from .dflux import DFlux
from .draft import Adaptive, Predictor, Proposal
from .model import PackedExperts
from .parallel import WIDTHS, Parallel, width_for
from .prompt_lookup import (
    CodePromptLookup,
    EditPromptLookup,
    GuardedPromptLookup,
    PromptLookup,
    WidePromptLookup,
)
from .replay import _hooks, _same
from .suffix import Suffix
from .wide_suffix import SeriesSuffix, WideSuffix

_EOS = (248044, 248046)


def accepted(proposed, choices, fixed):
    """Return the verified length, including the first correction or bonus."""
    if len(choices) != len(proposed) + 1:
        raise ValueError("Incomplete target block")
    take = 1
    for guess, actual in zip(proposed, choices[:-1], strict=True):
        if guess != actual or (not fixed and actual in _EOS):
            break
        take += 1
    return take


def _valid(layer, shape, device):
    w = layer.weight
    return (
        type(layer) is torch.nn.Linear
        and layer.bias is None
        and "forward" not in vars(layer)
        and w.shape == shape
        and w.dtype == torch.bfloat16
        and w.device == device
        and w.is_contiguous()
        and not w.is_neg()
    )


def _layout(model):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

    from .qkv import EXTRA, QKV, Projection

    text = model.model.language_model
    dev = text.embed_tokens.weight.device
    ple = text.layers[1].ple
    if not (
        type(ple) is m.Qwen4MoeTextPLELayer
        and ple.layer_idx == 1
        and ple.hc_count == 4
        and ple.hidden_size == 2048
        and "forward" not in vars(ple)
        and "_short_conv" not in vars(ple)
        and _valid(ple.key_proj, (8192, 2048), dev)
        and _valid(ple.value_proj, (2048, 2048), dev)
    ):
        raise ValueError("Unexpected lexical projection or convolution")
    modules = []
    extra = 0
    qkv_count = 0
    vectors = 0
    for owner, attr in dense.targets(model, "extended"):
        op = getattr(owner, attr)
        if not (
            type(op) is dense.PackedLinear
            and op._signature() == op._storage
            and "forward" not in vars(op)
        ):
            raise ValueError("Use prepare_ on the original packed model")
        w = op.packed
        hc = (op.out_features, op.in_features) in dense.HYPER
        is_qkv = attr == "in_proj_qkv" and type(w) is QKV and w.shape == QKV.shape
        is_extra = type(w) is Projection and w.shape == EXTRA.get(attr)
        extra += is_extra
        qkv_count += is_qkv
        if is_extra or is_qkv:
            vectors += w.tiles.vectorized
        if w.low.device != dev or not (
            is_qkv
            or is_extra
            or (
                getattr(w, "fragment_words" if hc else "lane_words", False)
                and w.bits in (4, 8, 12)
            )
        ):
            raise ValueError("Expected an interleaved extended dense projection")
        modules.append(op)
    if vectors not in (0, 110):
        raise ValueError("Expected a uniform Rust attention layout")
    if extra and (extra != 80 or qkv_count != 30):
        raise ValueError("Expected the complete set of Rust attention projections")
    if len(modules) != 273:
        raise ValueError("Unexpected Qwen4 projection count")
    for block in text.layers:
        mlp = block.mlp
        exp = mlp.experts
        shared = mlp.shared_expert
        if not (
            type(block) is m.Qwen4MoeTextDecoderLayer
            and type(mlp) is m.Qwen4MoeTextSparseMoeBlock
            and type(exp) is PackedExperts
            and exp._signature() == exp._storage
            and all(getattr(w, "fragment_words", False) for w in (exp.up, exp.down))
            and type(shared) is m.Qwen4MoeTextMLP
            and _valid(shared.gate_proj, (512, 2048), dev)
            and _valid(shared.up_proj, (512, 2048), dev)
            and _valid(shared.down_proj, (2048, 512), dev)
            and _valid(mlp.shared_expert_gate, (1, 2048), dev)
            and mlp.gate.weight.is_contiguous()
            and not mlp.gate.weight.is_neg()
            and mlp.gate.weight.device == dev
            and all("forward" not in vars(mod) for mod in (block, mlp, exp, shared))
        ):
            raise ValueError("Unexpected Qwen4 router, shared or packed experts")
        modules.append(exp)
        for op in (block.attn_hyper_connection, block.mlp_hyper_connection):
            if not _valid(op.block_inject_weight, (4, 8192), dev):
                raise ValueError("Unexpected residual injection")
        if block.layer_type == "linear_attention":
            linear = block.linear_attn
            if not all(
                _valid(op, (32, 2048), dev)
                for op in (linear.in_proj_a, linear.in_proj_b)
            ):
                raise ValueError("Unexpected DeltaNet coefficients")
        else:
            indexed = block.self_attn
            if not (
                _valid(indexed.k_proj, (512, 2048), dev)
                and _valid(indexed.v_proj, (512, 2048), dev)
                and _valid(indexed.indexer.index_qk_proj, (640, 2048), dev)
                and indexed.indexer.compress_ratio == 4
                and indexed.indexer.token_budget == 2048
            ):
                raise ValueError("Unexpected QSA projection")
            for layer, width in (
                (indexed.q_norm, 256),
                (indexed.k_norm, 256),
                (indexed.indexer.k_layernorm, 128),
                (indexed.indexer.q_layernorm, 128),
            ):
                if not (
                    layer.eps == 1e-6
                    and layer.group_size is None
                    and layer.weight.shape == (width,)
                    and layer.weight.dtype == torch.bfloat16
                    and layer.weight.device == dev
                    and layer.weight.is_contiguous()
                    and not layer.weight.is_neg()
                ):
                    raise ValueError("Unexpected QSA normalization")
    if text.hyper_connection_mixer.block_inject_weight is not None:
        raise ValueError("Unexpected final mixer")
    return tuple(modules)


def _check(a, b, what):
    if (
        a.shape != b.shape
        or a.dtype != b.dtype
        or not _same(a.contiguous(), b.contiguous())
    ):
        raise RuntimeError(f"Block verification failed synthetic {what}")


class Stream(Decoder):
    _rust_screen = False

    def __init__(
        self,
        model,
        attention,
        draft,
        stack,
        capacity=2048,
        screen_head=False,
        retain_prefill=False,
        screen_bits=5,
        rust_gate_kv=False,
        rust_ple=False,
        rust_striped_k=False,
        rust_delta=False,
        rust_int8=False,
        rust_short_mixer=False,
        rust_byte_attn=False,
        rust_dual_attn=False,
        native_head=False,
        *,
        window_limit=0,
    ):
        self._prefill_graphs = {}
        self._expert_rows = None
        self.packed_modules = _layout(model)
        self.front = front.install(model, attention, stack)
        self.short_residual = self._captured_residual = hc_tail._MODE.get()
        if self.short_residual and self.front is None:
            raise ValueError("Use a qualified short residual binding")
        self.rust_short_mixer = self._captured_short_mixer = rust_short_mixer
        self.rust_ple = self._captured_ple = rust_ple
        if rust_ple:
            from . import ple

            ple.qualify(
                model.model.language_model.layers[1].ple,
                self.front,
                attention=attention,
            )
        self.ple_panel = self._captured_ple_panel = ple_panel.prepare(
            model, self.front, rust_ple
        )
        self.prefill_bytes = (
            dense.retain_prefill(self.packed_modules, stack) if retain_prefill else 0
        )
        self.gate_kv = None
        self.gate_kv_bytes = 0
        if rust_gate_kv:
            from .gate_kv import Tables

            self.gate_kv = Tables(model.model.language_model, capacity)
            self.gate_kv_bytes = self.gate_kv.nbytes
        self._captured_tables = self.gate_kv
        self.delta = None
        self.delta_bytes = 0
        if rust_delta:
            from . import delta

            self.delta = delta.Tables(model.model.language_model)
            self.delta_bytes = self.delta.nbytes
        self._captured_delta = self.delta
        self.rust_byte_attn = self._captured_byte_attn = rust_byte_attn
        if rust_byte_attn:
            from . import byteproj

            byteproj.qualify(model.model.language_model)
        self.rust_dual_attn = self._captured_dual = rust_dual_attn
        self.rust_int8 = self._captured_int8 = rust_int8
        self.narrow_int8 = self._captured_narrow = front._NARROW_INT8.get()
        if self.narrow_int8 and (not rust_int8 or rust_dual_attn or rust_byte_attn):
            raise ValueError("Narrow INT8 requires the signed-byte tables")
        self.signed = None
        self.signed_bytes = 0
        if rust_int8:
            from . import dual, narrow_int8, signed

            tables = (
                dual if rust_dual_attn else narrow_int8 if self.narrow_int8 else signed
            )
            self.signed = tables.Tables(model.model.language_model)
            self.signed_bytes = self.signed.nbytes
        self._captured_signed = self.signed
        self.head = None
        self._only_ids = False
        if screen_head:
            from .winner import Screen

            gain = (
                model.model.language_model.hyper_connection_mixer.hc_norm.weight
                if screen_bits == 4
                else None
            )
            self.head = Screen(model.lm_head.packed, gain=gain, native=native_head)
        self._commit_plans = []
        self._flex = None
        super().__init__(model, attention, capacity, striped=rust_striped_k)
        self.window_limit = self._captured_limit = window_limit
        if window_limit:
            verify = self.attention.window.verify
            if verify._plan.get() is None:
                raise ValueError(
                    "Buffered verification requires attention.rust_window() during graph capture"
                )
            states = [self.private.get_recurrent_state(i) for i in self.coeff]
            self._flex = verify._Flexible(states, window_limit)
        self._captured_buffer = self._flex
        self.predictor = None
        self._reuse_suffix = False
        self._wide_suffix = False
        self._series = False
        self._periodic = False
        self._count_hint = False
        self._double_suffix = False
        self._quad_suffix = False
        self._octet_suffix = False
        self._code_lookup = False
        self._rust_choice = None
        self._prompt_lookup = False
        self._prompt_lookup_127 = False
        self._repeat_edits = False
        self._guard_edits = False
        self.prompt_spans = []
        self.copied = []
        self.accepted = []
        self.checked = []
        self.paired_steps = []
        self.drafted = None
        if draft is not None:
            if (
                type(draft) is not Proposal
                or type(draft.depth) is not int
                or type(draft.adaptive) is not bool
                or type(draft.rust_shortlist) is not bool
                or (
                    draft.rust_shortlist and (draft.kind != "mtp" or not draft.adaptive)
                )
                or (
                    draft.thresholds is not None
                    and (draft.kind != "mtp" or not draft.adaptive or draft.depth != 7)
                )
                or type(draft.wide_suffix) is not bool
                or type(draft.octet_suffix) is not bool
                or type(draft.compact_graphs) is not bool
                or (
                    draft.compact_graphs
                    and not (
                        draft.kind == "mtp"
                        and draft.depth == 7
                        and draft.adaptive
                        and draft.octet_suffix
                        and draft.rust_shortlist
                        and not draft.rust_screen
                    )
                )
                or type(draft.cycle_width) is not int
                or draft.cycle_width not in (128, 256, 512, 1024)
                or (draft.cycle_width == 1024 and not draft.compact_graphs)
                or (
                    draft.cycle_width >= 256
                    and not (
                        draft.octet_suffix
                        and draft.rust_shortlist
                        and not draft.rust_screen
                        and draft.kind == "mtp"
                    )
                )
                or (draft.octet_suffix and not draft.quad_suffix)
                or type(draft.quad_suffix) is not bool
                or (draft.quad_suffix and not draft.double_suffix)
                or type(draft.double_suffix) is not bool
                or (draft.double_suffix and not draft.wide_suffix)
                or type(draft.rust_screen) is not bool
                or (
                    draft.rust_screen
                    and (not draft.wide_suffix or self.head is None or screen_bits != 4)
                )
                or type(draft.rust_mixer) is not bool
                or (draft.rust_mixer and not draft.double_suffix)
                or type(draft.attn_tile) is not int
                or draft.attn_tile not in (16, 32)
                or (draft.attn_tile == 32 and not draft.double_suffix)
                or type(draft.expert_tile) is not int
                or draft.expert_tile not in (8, 32)
                or (draft.expert_tile == 32 and not draft.double_suffix)
                or draft.kind not in ("mtp", "dflash", "dflux")
                or (
                    draft.kind == "dflux"
                    and (not draft.adaptive or self.capacity != 2048)
                )
                or (
                    draft.depth not in ((5, 7) if draft.kind == "mtp" else (7,))
                    if draft.adaptive
                    else not 1 <= draft.depth <= (3 if draft.kind == "mtp" else 7)
                )
            ):
                raise ValueError(
                    "Expected a local draft from load_mtp, load_dflash or load_dflux"
                )
            self._rust_screen = draft.rust_screen
            self._attach(draft, stack)

    @torch.inference_mode()
    def prepare_prefill(self, n):
        """Prepare a reusable graph for this many prompt IDs on the owning stream."""
        from . import prefill_graph as pg

        pg._validate_size(n, self.capacity)
        pg._validate_owner(self)
        if self._expert_rows is not None:
            raise RuntimeError("Expert row reuse cannot capture a prefill graph")
        if n not in self._prefill_graphs:
            self.busy = True
            try:
                self._prefill_graphs[n] = pg.Plan(self, n)
            finally:
                self.busy = False

    @torch.inference_mode()
    def clear_prefill_graphs(self):
        """Release the captured prefill pools without changing the decode graphs."""
        from . import prefill_graph as pg

        pg._validate_owner(self)
        self._prefill_graphs.clear()

    def reuse_expert_rows(self, *, compact=True):
        """Reuse exact per-layer expert rows across related serial prompts.

        One trusted caller, one immutable model. The first prefill is
        retained for this scope only. Each request (13..32768 input tokens)
        still builds its own attention cache. Compact only missed rows
        in large experts. Set compact=False for the original whole-tile
        control. Yields per-request counts.
        """
        from . import reuse

        return reuse.scope(self, compact=compact)

    def _front(self, ids, *, cache=None, deferred=None):
        with front.active(self.front, ids, deferred=deferred):
            if self._expert_rows is not None:
                with self._expert_rows.prefill(ids, cache, deferred):
                    return super()._prefill(ids, cache=cache)
            return super()._prefill(ids, cache=cache)

    def _prefill(self, ids):
        plan = self._prefill_graphs.get(ids.size(1))
        if plan is not None and self.busy:
            return plan.replay(ids)[0]
        from . import prompt_mix

        with prompt_mix.prefill(self):
            return self._front(ids)

    def _capture(self):
        att = self.attention
        self.tables = att.tables.lookup(self.device)
        self.coeff = {}
        for i, layer in enumerate(self.text.layers):
            if i not in self.prefixes:
                values = att.decay.coefficients(layer.linear_attn)
                if values is None:
                    raise ValueError("Missing prequalified decay tables")
                self.coeff[i] = values[1]
        if self.cpu or self.tables is None:
            raise ValueError(
                "Use fully resident packed weights and verified activation tables"
            )
        if self.rust_short_mixer or self.short_residual in ("mixer", "both"):
            from . import mixer

            mixer.ready(self)
        super()._capture()
        if self.head is not None:
            self.head.prepare(self.logits)

    def _body(self):
        return target.forward(self, self.token)[0]

    def _attach(self, draft, stack):
        modules = tuple(draft.network.modules()) + tuple(draft.head.modules())
        if _hooks(modules) or any(m.training for m in modules):
            raise ValueError("Use an uninstrumented proposal model in eval mode")
        if any(
            v.device != self.device
            for m in modules
            for d in (m._parameters, m._buffers)
            for v in d.values()
            if v is not None
        ):
            raise ValueError("Expected a local draft on the target GPU")
        if draft.kind == "mtp":
            stack.enter_context(self.attention.optimize(draft.network))
        self.adaptive = draft.adaptive
        if draft.kind == "mtp":
            cls = Adaptive if draft.adaptive else Predictor
            widths = (
                tuple(range(2, draft.depth + 2))
                if draft.adaptive
                else (draft.depth + 1,)
            )
        else:
            cls = DFlux if draft.kind == "dflux" else Parallel
            widths = WIDTHS if draft.adaptive else (draft.depth + 1,)
        if draft.wide_suffix:
            if not (
                cls is Adaptive
                and draft.depth == 7
                and self.front is not None
                and self.capacity in (2048, 4096, 8192, 16384, 32768)
            ):
                raise ValueError(
                    "A wide suffix needs adaptive MTP7 and Rust expert routing"
                )
            widths += (16,)
            if draft.double_suffix:
                from .batch import _tiled_ready, _wide_ready

                _wide_ready(self, linked=True)
                if draft.expert_tile == 32:
                    _tiled_ready(self)
                widths += (32,)
                if draft.quad_suffix:
                    widths += (64,)
                    if draft.octet_suffix:
                        widths += (128,)
                        if draft.cycle_width >= 256:
                            widths += (256,)
                            if draft.cycle_width >= 512:
                                widths += (512,)
                                if draft.cycle_width == 1024:
                                    widths += (1024,)
        fixed = front._FIXED_QSA.get()
        if 512 in widths and fixed is None:
            raise ValueError("Use fixed compact QSA at 512 or 1024 positions")
        if 1024 in widths and not front._DEVICE_PREFLIGHT.get():
            raise ValueError("Use device preflight for 1024 positions")
        if fixed is not None and (
            self.capacity != 32768
            or self.rust_striped_k
            or 128 not in widths
            or not front._LINKED_QSA.get()
            or front._QSA_BANDS.get()
        ):
            raise ValueError("Fixed QSA expects a private 32K unstriped verifier")

        def capture(n):
            return target.Block(
                self,
                n,
                cls.taps,
                expert_tile=draft.expert_tile if n >= 32 else 8,
                attn_tile=draft.attn_tile if n >= 32 else 16,
                rust_mixer=draft.rust_mixer and n >= 32,
            )

        def select(n):
            if fixed is None or n < 128:
                return capture(n)
            # One long graph per width. Keep all 16-row causal windows.
            with self.attention.compact_suffix(width=fixed) as seen:
                graph = capture(n)
            if seen != [(32768, 16)] * (target._capture_passes(graph) * 10 * (n // 16)):
                raise RuntimeError("Incomplete fixed QSA capture")
            graph.fixed = fixed
            return graph

        self.blocks = {n: select(n) for n in widths}
        self.block = self.blocks[widths[-1]]
        self.minimum = widths[0]
        self.predictor = cls(self, draft)
        self.modules += modules
        self.methods += tuple((m, vars(m).get("forward")) for m in modules)
        self.children += tuple(
            (m._modules, k, v) for m in modules for k, v in m._modules.items()
        )
        self.tensors += tuple(
            (d, k, v, v.data_ptr(), None if v.is_inference() else v._version)
            for m in modules
            for d in (m._parameters, m._buffers)
            for k, v in d.items()
            if v is not None
        )
        pending = [] if front._SHARED_PREFLIGHT.get() else None
        for block in self.blocks.values():
            linked = block.width in (32, 64, 128, 256, 512, 1024)
            if pending is not None and linked:
                pending.append(block)
            else:
                self._preflight(block)
            if (
                front._LINKED_QSA.get()
                and linked
                and getattr(block, "fixed", None) is None
            ):
                target.pair_linked(block, cls.taps, _pending=pending)
                if front._QSA_BANDS.get() and block.width in (128, 256):
                    target.partition_linked(block, cls.taps, _pending=pending)
        if pending:
            from . import preflight

            preflight.shared(self, pending, front._REUSE_PREFLIGHT.get())

    def _ready(self):
        return (
            type(self.window_limit) is int
            and self.window_limit == self._captured_limit
            and all(plan.ready(self) for plan in self._commit_plans)
            and self._flex is self._captured_buffer
            and (self._flex is None or self._flex.limit == self.window_limit)
            and self.rust_short_mixer is self._captured_short_mixer
            and self.short_residual is self._captured_residual
            and self.rust_ple is self._captured_ple
            and self.ple_panel is self._captured_ple_panel
            and (
                self.ple_panel is None or self.ple_panel.ready(self.text.layers[1].ple)
            )
            and self.rust_byte_attn is self._captured_byte_attn
            and self.rust_int8 is self._captured_int8
            and self.rust_dual_attn is self._captured_dual
            and self.narrow_int8 is self._captured_narrow
            and self.signed is self._captured_signed
            and (self.signed is None or self.signed.ready())
            and self.delta is self._captured_delta
            and (self.delta is None or self.delta.ready())
            and self.gate_kv is self._captured_tables
            and (self.gate_kv is None or self.gate_kv.ready())
            and (self.head is None or self.head.ready())
            and super()._ready()
            and all(op._storage == op._signature() for op in self.packed_modules)
        )

    def _preflight(self, block, *, restart=False):
        # Only synthetic inputs at graph construction, never the user's prompt.
        width = block.width
        ids = (torch.arange(19, device=self.device) * 13 + 135).view(1, -1)
        cache = self._prefill(ids).cache
        tokens = (torch.arange(width, device=self.device) * 23 + 112).view(-1, 1)
        # Every live cache view and both counters must match before a
        # committed prefix can seed the next reference step. Save the
        # logits as _step reuses its buffer. Each trial of the candidate
        # starts from the same post-forward state and runs a full rollback.
        trials = front._REUSE_PREFLIGHT.get()
        reuse = None
        if (
            trials is not None
            and width in (32, 64, 128, 256, 512, 1024)
            and not restart
        ):
            from .preflight import Trial

            reuse = Trial(self, block, cache, ids.size(1))
        checked = []
        for take in range(1, width + 1):
            if take == 1 or restart:
                self._load(cache, ids.size(1))
                checked.clear()
            for t in tokens[len(checked) : take].split(1):
                checked.append(self._step(t).clone())
            scores = torch.cat(checked)
            expected = [(name, x.clone()) for name, x, _ in self._views(cache)]
            if reuse is None:
                self._load(cache, ids.size(1))
                actual = block.verify(tokens[:1], tokens[1:])
            else:
                actual = reuse.forward(tokens, take)
            block.commit(self, take)
            if getattr(self, "_flex", None) is not None:
                self._flex.finish()
            _check(actual[:take], scores, "logits")
            if self.head is not None and take == width:
                if width in (16, 32, 64, 128):
                    if self._rust_screen:
                        self.head.panels(block.logits, self.front)
                    screened = self._screen(block.logits)
                    for fixed in (True, False):
                        if not torch.equal(
                            self._pick(screened, fixed, None),
                            self._pick(scores, fixed, None),
                        ):
                            raise RuntimeError("Wide head changed a greedy choice")
                else:
                    self.head.prepare(block.logits)
            if self.position.item() != self.length or self.length != ids.size(1) + take:
                raise RuntimeError("Unexpected rollback length")
            for (name, x), (key, y, _) in zip(
                expected, self._views(cache), strict=True
            ):
                if key != name:
                    raise RuntimeError("Unexpected cache order")
                _check(x, y, name)
        if reuse is not None:
            trials.append(reuse.summary())

    def _inputs(self, ids):
        plan = self._prefill_graphs.get(ids.size(1))
        if plan is not None:
            return plan.replay(ids)
        return self._raw_inputs(ids)

    def _raw_inputs(self, ids, *, cache=None, deferred=None):
        from . import prompt_mix

        # Install the computation first. MTP's input tap and multi-layer
        # draft taps must observe it, including when the fast path does
        # not call the original residual implementation.
        with prompt_mix.prefill(self):
            return self._collect_inputs(ids, cache=cache, deferred=deferred)

    def _collect_inputs(self, ids, *, cache=None, deferred=None):
        if self.predictor is None:
            return self._front(ids, cache=cache, deferred=deferred), None
        captured = {}

        def save_input(fn, x):
            captured[0] = x
            return fn(x)

        def observe(index):
            def save_output(fn, *args, **kwargs):
                result = fn(*args, **kwargs)
                captured[index] = result[0]
                return result

            return save_output

        taps = self.predictor.taps
        replace = self.attention.integration._replace
        with ExitStack() as stack:
            if taps:
                for i in taps:
                    stack.enter_context(
                        replace(self.text.layers[i].attn_hyper_connection, observe(i))
                    )
            else:
                stack.enter_context(
                    replace(self.text.hyper_connection_mixer, save_input)
                )
            out = self._front(ids, cache=cache, deferred=deferred)
        if taps:
            # One additional hidden vector is needed for the first decode call.
            tail = self.predictor.capacity + 1
            features = torch.cat([captured[i][:, -tail:] for i in taps], -1)
        else:
            features = captured[0]
        return out, features

    def enable_rust_choice(self, enabled=True):
        """Opt in to a full-vocabulary BF16 reduction on unmasked target blocks."""
        from threading import get_ident

        from . import choice

        if type(enabled) is not bool:
            raise ValueError("Expected a boolean choice switch")
        if (
            self.closed
            or self.busy
            or self.owner != get_ident()
            or self.stream != torch.cuda.current_stream(self.device)
            or not self._ready()
        ):
            raise RuntimeError("Prepare choices on an idle owning stream")
        if enabled:
            if self._rust_choice is None:
                self._rust_choice = choice.prepare(self)
        else:
            self._rust_choice = None

    def _pick(self, logits, fixed, forced):
        if forced is not None:
            return forced.view(-1, 1)
        if not fixed and self._rust_choice is not None:
            result = self._rust_choice.lookup(logits)
            if result is not None:
                return result
        values = logits[:, -1].float()
        if fixed:
            values.index_fill_(1, self.eos, -torch.inf)
        return values.argmax(-1, keepdim=True)

    def _screen(self, z):
        if self._rust_screen and z.size(0) in (16, 32, 64, 128):
            if z.size(0) <= 32:
                return self.head.select(z)
            return torch.cat([self.head.select(part).clone() for part in z.split(32)])
        if z.size(0) in (32, 64, 128):
            return torch.cat([self.head.select(part).clone() for part in z.split(8)])
        if z.size(0) == 16:
            # select(8) returns the same graph-owned tensor on every replay.
            return torch.cat((self.head.select(z[:8]).clone(), self.head.select(z[8:])))
        return self.head.select(z)

    def _score(self, z):
        if self.head is None:
            return z
        if self._only_ids:
            return self._screen(z)
        if z.size(0) in (32, 64, 128):
            return torch.cat(
                [target._linear(self.model.lm_head, part) for part in z.split(16)]
            )
        return target._linear(self.model.lm_head, z)

    def _step(self, token):
        if self._flex is not None:
            self._flex.finish()
        return self._score(super()._step(token))

    def _generate(self, ids, count, fixed, streamer, output_logits, replay):
        self._only_ids = not output_logits and replay is None
        try:
            result = self._sample(ids, count, fixed, streamer, output_logits, replay)
            if self._flex is not None:
                self._flex.finish()
            return result
        finally:
            self._only_ids = False
            if self._flex is not None and (self._flex.width or self._flex.used):
                # Interrupted requests must never seed the next prefill.
                self._flex.reset()

    def enable_suffix(
        self,
        enabled=True,
        *,
        wide=False,
        series=False,
        double=False,
        quad=False,
        octet=False,
        periodic=False,
        count_hint=False,
        prompt_lookup=False,
        prompt_lookup_127=False,
        repeat_edits=False,
        guard_edits=False,
        code_lookup=False,
    ):
        """Propose repeats in this answer and optionally spans of its own prompt."""
        if type(enabled) is not bool or (
            enabled
            and not (isinstance(self.predictor, Adaptive) and self.predictor.depth == 7)
        ):
            raise ValueError("Suffix proposals require adaptive MTP with depth seven")
        if type(wide) is not bool or (wide and not (enabled and 16 in self.blocks)):
            raise ValueError(
                "Load adaptive MTP7 with wide_suffix=True before enabling it"
            )
        if type(series) is not bool or (series and not wide):
            raise ValueError("Decimal fields require the 16-position suffix path")
        if type(double) is not bool or (double and not (series and 32 in self.blocks)):
            raise ValueError("Prepare and enable 32-position series verification")
        if type(quad) is not bool or (quad and not (double and 64 in self.blocks)):
            raise ValueError("Prepare and enable 64-position series verification")
        if type(octet) is not bool or (octet and not (quad and 128 in self.blocks)):
            raise ValueError("Prepare and enable 128-position series verification")
        if type(prompt_lookup) is not bool or (prompt_lookup and not octet):
            raise ValueError("Prompt lookup needs the 128-position verification path")
        if type(prompt_lookup_127) is not bool or (
            prompt_lookup_127 and not prompt_lookup
        ):
            raise ValueError("Wide prompt proposals need prompt lookup")
        if type(code_lookup) is not bool or (
            code_lookup and (not prompt_lookup or prompt_lookup_127)
        ):
            raise ValueError("Code lookup needs prompt lookup without wide edits")
        if code_lookup and getattr(self, "head", None) is not None:
            raise ValueError("Code lookup requires a full target vocabulary")
        if type(repeat_edits) is not bool or (repeat_edits and not prompt_lookup_127):
            raise ValueError("Repeated edits require wide prompt lookup")
        if type(guard_edits) is not bool or (guard_edits and not repeat_edits):
            raise ValueError("Guarded edits require repeated edits")
        if type(periodic) is not bool or (periodic and not octet):
            raise ValueError("Periodic fields require 128-position series verification")
        if type(count_hint) is not bool or (count_hint and not periodic):
            raise ValueError("Use count_hint with periodic fields")
        self._count_hint = count_hint
        self._periodic = periodic
        self._guard_edits = guard_edits
        self._repeat_edits = repeat_edits
        self._prompt_lookup_127 = prompt_lookup_127
        self._code_lookup = code_lookup
        self._prompt_lookup = prompt_lookup
        self._octet_suffix = octet
        self._quad_suffix = quad
        self._double_suffix = double
        self._series = series
        self._reuse_suffix = enabled
        self._wide_suffix = wide

    def _sample(self, ids, count, fixed, streamer, output_logits, replay):
        suffix = None
        self.cycle_cuts = []
        if self._series:
            suffix = SeriesSuffix()
            suffix.octet = self._octet_suffix
            suffix.periodic = self._periodic
            if self._count_hint:
                suffix.hint(ids[0, -2048:].tolist(), self.cycle_cuts)
            suffix.cycle_width = (
                1024
                if 1024 in self.blocks
                else 512
                if 512 in self.blocks
                else 256
                if 256 in self.blocks
                else 128
            )
        elif self._reuse_suffix:
            suffix = WideSuffix() if self._wide_suffix else Suffix()
        self.series_blocks = 0
        self.periodic_steps = []
        self.prompt_spans = []
        self.copied = []
        self.accepted = []
        self.checked = []
        self.paired_steps = []
        self.qsa_groups = []
        branches = getattr(self, "_branches", None)
        self.branch_events = []
        self.drafted = [] if isinstance(self.predictor, Adaptive) else None
        if self.drafted is not None and getattr(
            self.predictor, "compact_graphs", False
        ):
            self.predictor.direct.clear()
        if self.predictor is None or count <= self.minimum:
            return super()._generate(ids, count, fixed, streamer, output_logits, replay)
        tiers = getattr(self.predictor, "tiers", None)
        prompt = ids.cpu() if streamer or tiers is not None else None
        if tiers is not None:
            tiers.begin(self.predictor, prompt[0].tolist())
        if streamer:
            streamer.put(prompt)
        forced = (
            None
            if replay is None
            else torch.tensor(replay, device=self.device, dtype=torch.long)
        )
        proposer = WidePromptLookup if self._prompt_lookup_127 else PromptLookup
        if self._repeat_edits:
            proposer = GuardedPromptLookup if self._guard_edits else EditPromptLookup
        if self._code_lookup:
            lookup = CodePromptLookup(ids[0].tolist(), self.blocks)
        else:
            lookup = proposer(ids[0].tolist()) if self._prompt_lookup else None
        out, features = self._inputs(ids)
        token = self._pick(out.logits, fixed, None if forced is None else forced[:1])
        first = token.cpu().view(1)
        outputs = [first.item()]
        if tiers is not None:
            tiers.commit(self.predictor, outputs, 1)
        saved = [out.logits.clone()] if output_logits else []
        if streamer:
            streamer.put(first)
        if fixed or outputs[0] not in _EOS:
            self._load(out.cache, ids.size(1))
            self.predictor.prime(features, ids)
            self.predictor.tokens[:, :1].copy_(token)
        del out, features
        take = 1
        while len(outputs) < count and (fixed or outputs[-1] not in _EOS):
            offset = len(outputs)
            if count - offset < self.minimum:
                # Never even evaluate a speculative token past the cache limit.
                logits = self._step(token)
                token = self._pick(
                    logits,
                    fixed,
                    None if forced is None else forced[offset : offset + 1],
                )
                item = token.cpu().view(1)
                outputs.append(item.item())
                if output_logits:
                    saved.append(logits.clone())
                if streamer:
                    streamer.put(item)
                continue
            if isinstance(self.predictor, Adaptive):
                if self._double_suffix:
                    suffix.extend = bool(
                        self.checked
                        and self.checked[-1] >= 15
                        and self.checked[-1] == self.accepted[-1]
                    )
                    suffix.extend_again = (
                        self._quad_suffix and suffix.extend and self.checked[-1] >= 31
                    )
                budget = count - offset - 1
                span = lookup.find(outputs, budget) if lookup is not None else None
                if span is not None:
                    start, hint = span
                else:
                    hint = (
                        () if suffix is None else suffix.continuation(outputs, budget)
                    )
                guess, drafted = self.predictor.propose(take, count - offset, hint)
                if suffix is not None:
                    self.copied.append(self.predictor.copied)
                    if span is not None:
                        if self.predictor.copied:
                            self.prompt_spans.append((len(self.checked), start))
                    elif (
                        self._series
                        and suffix.series
                        and self.predictor.copied in (14, 30, 62, 126, 254, 510, 1022)
                    ):
                        self.series_blocks += 1
                        if suffix.from_cycle:
                            self.periodic_steps.append(len(self.checked))
                self.drafted.append(drafted)
                width = guess.size(0) + 1
            elif self.adaptive:
                candidates, probability = self.predictor.predict(take)
                if isinstance(self.predictor, DFlux) and self.predictor.cost != 8:
                    width = width_for(
                        probability.tolist(), count - offset, cost=self.predictor.cost
                    )
                else:
                    width = width_for(probability.tolist(), count - offset)
                guess = candidates[: width - 1]
            else:
                width = self.block.width
                guess = self.predictor.predict(take)
            branch = (
                branches.get(width - 1)
                if branches
                and forced is None
                and drafted == width - 1
                and not self.predictor.copied
                else None
            )
            if branch is not None and not (
                self._leaf_minimum <= self.predictor.secondary <= 1.0
            ):
                # A non-finite or low-confidence sibling falls back to the
                # ordinary verified chain with its primary candidate intact.
                branch = None
            if branch is not None:
                guess = torch.cat((guess, self.predictor.alternate))
                base = branch
                block = base
            else:
                base = self.blocks[width]
                block = target.for_length(base, self.length)
            if getattr(base, "fixed", None) is not None:
                self.qsa_groups.append((len(self.checked), self.length, base.fixed))
            elif getattr(base, "bands", None) is not None:
                group = (
                    16
                    if block is base.paired
                    else 2
                    if block is base
                    else 8
                    if block is base.bands[8]
                    else 4
                )
                self.qsa_groups.append((len(self.checked), self.length, group))
            if block is getattr(base, "paired", None):
                self.paired_steps.append(len(self.checked))
            logits = block.verify(token, guess)
            picks = self._pick(
                logits,
                fixed,
                None if forced is None else forced[offset : offset + width],
            )
            # Transfer proposal IDs and all target choices together.
            observed = torch.cat((guess, picks)).flatten().cpu()
            candidates = observed[: len(guess)].tolist()
            selected = observed[len(guess) :]
            actual = selected.tolist()
            features = block.features
            if branch is None:
                take = accepted(candidates, actual, fixed)
                block.commit(self, take)
            else:
                from . import leaves

                take, last, switched = leaves.decide(candidates, actual, fixed)
                block.commit(self, last)
                self.branch_events.append((len(self.checked), width - 1, switched))
                if switched:
                    # Only the final score, next-draft feature and bonus come from the other leaf.
                    j = width - 1
                    selected[j] = selected[-1]
                    actual[j] = actual[-1]
                    picks = torch.cat((picks[:j], picks[-1:]))
                    features = torch.cat((features[:j], features[-1:]))
                    if output_logits:
                        logits = torch.cat((logits[:j], logits[-1:]))
            self.checked.append(width - 1)
            self.accepted.append(take - 1)
            committed = actual[:take]
            outputs.extend(committed)
            if tiers is not None:
                tiers.commit(self.predictor, committed, len(outputs))
            if streamer:
                for piece in selected[:take].split(1):
                    streamer.put(piece)
            if output_logits:
                saved.extend(logits[:take].clone().split(1))
            self.predictor.remember(features, picks, take)
            token = picks[take - 1 : take]
        if streamer:
            streamer.end()
        return outputs, saved

    def w3_prefill_plan(self):
        """Once per immutable W3 model, before timing or graph capture."""
        from .w3 import ColumnPlan

        if len(self.text.layers) != 40 or self.front is None:
            raise ValueError("Use an accelerated full W3 decoder")
        return ColumnPlan(
            w
            for layer in self.text.layers
            for w in (layer.mlp.experts.up, layer.mlp.experts.down)
        )

    def prompt_mixer(self, *, heads=False, head_tiles=None):
        """Fuse the hyper-connection up projection during fresh serial prefill.

        Use an idle accelerated decoder without prefill graphs. The launch
        counters cover only prompts of 256..32768 positions. Keep the
        decoder and its weights private throughout this context. Set heads
        to also join the down and injection projections above 6144 rows
        after the synthetic BLAS comparison for each new length. Use rows64
        for larger tiles or panels64 to also transpose the fixed weights
        into 64-column panels. Retained panels cost up to 320 MiB.
        """
        from . import prompt_mix

        return prompt_mix.install(self, heads=heads, head_tiles=head_tiles)

    def staged_prefill(self, *, fused=False):
        """Scope W3 prompt acceleration around the lifetime of a worker.

        On the ordinary fresh serial path, prompts of 8193..32768 tokens
        stay packed with an extended, checked job table. Pre-existing
        graphs replay their captured operations. Keep weights immutable.
        """
        if type(fused) is not bool or (fused and self.tables is None):
            raise ValueError("Fused W3 requires the accelerated BF16 lookup tables")
        return front._staged_prefill(
            self.w3_prefill_plan(), gate=self.tables[0] if fused else None
        )

    def staged_bf16_prefill(self):
        """Use the original BF16 expert planes on fresh or checked short prompts."""
        from . import exponent_stage

        if self.tables is None or len(self.text.layers) != 40:
            raise ValueError("Expected the qualified Qwen4 BF16 stream")
        for layer in self.text.layers:
            pair = layer.mlp.experts
            exponent_stage._weights(pair.up, (256, 1024, 2048), self.device)
            exponent_stage._weights(pair.down, (256, 2048, 512), self.device)
        return exponent_stage.enabled(self.tables[0])

    def _check_w3(self):
        from . import trellis
        from .symmetric import Symmetric

        if (
            self.head is not None
            or self.predictor is not None
            or len(self.text.layers) != 40
            or any(
                type(w) is not trellis.Expert or not getattr(w, "rust_w3", False)
                for layer in self.text.layers
                for w in (layer.mlp.experts.up, layer.mlp.experts.down)
            )
            or type(self.text.layers[0].linear_attn.in_proj_qkv.packed) is not Symmetric
        ):
            raise ValueError(
                "Use 80 cyclic W3 expert projections and INT8 attention without a draft or head index"
            )

    def w3_batch128(
        self, *, fused, grouped=False, interleaved=False, striped=False, quad=False
    ):
        """Capture a full-vocabulary W3 wave with optional 32-slot QSA groups."""
        if type(quad) is not bool or (quad and interleaved is not True):
            raise ValueError("Four-channel projections require interleaved rows")
        if type(striped) is not bool or (striped and interleaved is not True):
            raise ValueError("Striped DeltaNet requires interleaved projections")
        if type(interleaved) is not bool or (interleaved and grouped is not True):
            raise ValueError("Interleaved attention requires the grouped wave")
        if type(grouped) is not bool or (grouped and fused is not True):
            raise ValueError("The grouped wave requires the fused path")
        if type(fused) is not bool or self.capacity != 2048:
            raise ValueError("Use a boolean fusion switch and 2048 positions")
        self._check_w3()
        with (
            front.w3_tile_shapes(("w3_planar", 8), ("w3_planar", 8)),
            front.w3_tile_vectors(True),
            front._column_tiles(None),
            front.paired_panel(True, mixed=fused),
            self.attention.rust_batch_state(
                period=8,
                warps=4 if striped else 16,
                **({"vector": True, "pack_exponents": True} if grouped else {}),
            ),
        ):
            worker = self.batch(
                128,
                expert_tile=32,
                attn_tile=32,
                compact_jobs=True,
                rust_mixer=True,
                rust_vocab32=True,
                group_ple=fused,
                row_norm=fused,
                **({"group_qsa": True, "rust_group_qsa": True} if grouped else {}),
                **({"interleaved": True} if interleaved else {}),
                **({"quad": True} if quad else {}),
            )
        return worker.set_prefill_group(8)

    def w3_queue32(
        self,
        *,
        planar=False,
        paired=False,
        state=None,
        rust_vocab32=False,
        vector_state=False,
        pack_state_exponents=False,
        vector_tiles=False,
        mixed_panel=False,
        column_fma=False,
        group_ple=False,
        row_norm=False,
        group_qsa=False,
        rust_group_qsa=False,
    ):
        """Capture a 32-slot W3 FIFO with eight-request grouped prefill.

        All shape decisions happen before capture. Only the optional state
        write period needs a live command word during graph replay. As in
        batch(), ownership stays with the current decoder and CUDA stream.
        """
        if type(rust_group_qsa) is not bool or (
            rust_group_qsa and group_qsa is not True
        ):
            raise ValueError("Rust attention requires grouped QSA")
        if type(group_qsa) is not bool:
            raise ValueError("Use a boolean grouped QSA switch")
        if type(row_norm) is not bool:
            raise ValueError("Expected a boolean row normalization switch")
        if type(group_ple) is not bool:
            raise ValueError("Use a boolean grouped PLE switch")
        if type(column_fma) is not bool or (column_fma and vector_tiles is not True):
            raise ValueError("Column-first FMA requires W3 vector tiles")
        if type(vector_tiles) is not bool:
            raise ValueError("Use a boolean for tiled W3 vectors")
        if type(pack_state_exponents) is not bool or (
            pack_state_exponents and vector_state is not True
        ):
            raise ValueError("Exponent packing requires vector state")
        if type(vector_state) is not bool:
            raise ValueError("Use a boolean for vector state")
        if type(planar) is not bool or type(paired) is not bool:
            raise ValueError("Expected two boolean kernel settings")
        if state is not None and (
            type(state) is not tuple
            or len(state) != 2
            or type(state[0]) is not int
            or not 1 <= state[0] <= 16
            or type(state[1]) is not int
            or (state[0] > 4 and state[1] != 16)
            or state[1] not in (4, 8, 16)
        ):
            raise ValueError("Expected a (period, warps) pair or None")
        if vector_state and state != (8, 16):
            raise ValueError("Vector state requires (8, 16)")
        self._check_w3()
        if type(rust_vocab32) is not bool:
            raise ValueError("Expected a boolean W4 vocabulary switch")
        up, down = (("w3_planar", 8),) * 2 if planar else (("w3", 4), ("w3", 8))
        with ExitStack() as stack:
            stack.enter_context(front.w3_tile_shapes(up, down))
            stack.enter_context(front.w3_tile_vectors(vector_tiles))
            columns = None
            if column_fma:
                from .w3 import ColumnPlan

                columns = ColumnPlan(
                    w
                    for layer in self.text.layers
                    for w in (layer.mlp.experts.up, layer.mlp.experts.down)
                )
            stack.enter_context(front._column_tiles(columns))
            stack.enter_context(front.paired_panel(paired, mixed=mixed_panel))
            if state is not None:
                stack.enter_context(
                    self.attention.rust_batch_state(
                        period=state[0],
                        warps=state[1],
                        **({"vector": True} if vector_state else {}),
                        **({"pack_exponents": True} if pack_state_exponents else {}),
                    )
                )
            worker = self.batch(
                32,
                skip_idle=True,
                expert_tile=32,
                attn_tile=32,
                rust_mixer=True,
                rust_vocab32=rust_vocab32,
                **({"group_ple": True} if group_ple else {}),
                **({"row_norm": True} if row_norm else {}),
                **({"group_qsa": True} if group_qsa else {}),
                **({"rust_group_qsa": True} if rust_group_qsa else {}),
            )
        worker._column_plan = worker._captured_columns = columns
        plan = worker._state_plan
        if (
            state != (None if plan is None else (plan.period, plan.warps))
            or getattr(plan, "vector", False) is not vector_state
            or getattr(plan, "pack_exponents", False) is not pack_state_exponents
        ):
            raise RuntimeError("Unexpected surrounding DeltaNet state policy")
        return worker.set_prefill_group(8)

    def concurrent_mtp(
        self,
        width,
        *,
        shared_qo=False,
        shared_routes=False,
        fixed=False,
        prefill_interval=0,
        bf16_tiles=False,
        window_limit=0,
    ):
        """Build a cohort of four or eight independent speculative decoders.

        Set fixed=True at graph construction to mask EOS at every step.
        shared_qo batches Q and O. Add shared_routes for the routed MLP.
        Four requests support depths 1, 2, 3 and 7. Eight support 1 and 3.
        The ordinary adaptive MTP7 policy supplies the network for depth 7,
        but the cohort always proposes a fixed number of tokens per step.

        For MTP3 or MTP7, window_limit=8, 12 or 16 retains accepted
        FP32 updates until the next window would cross that limit or
        the slot finishes. Zero commits at every verification.

        bf16_tiles shares paired vector BF16 expert panels across up
        to 32 slots for four MTP7 requests or eight MTP3 requests.

        For eight prompts forming two groups of four, prefill_interval
        allows the first four to decode every 5, 10 or 20 layers of the
        second group's prefill, starting before layer zero. With a token
        stream set emit_groups=True to use it. Zero disables it.
        """
        from .concurrent_mtp import Cohort

        return Cohort(
            self,
            width,
            shared_qo=shared_qo,
            shared_routes=shared_routes,
            fixed=fixed,
            prefill_interval=prefill_interval,
            bf16_tiles=bf16_tiles,
            window_limit=window_limit,
        )

    def batch(
        self,
        width,
        *,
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
    ):
        """Prepare independent single-token requests.

        With 17..64 rows, skip_idle can suppress expert jobs of completed
        requests. Other operations retain the captured batch dimensions.
        With 17..128 rows, expert_tile=32 shares up to four MMA fragments
        per weight tile. Use ordinary Rust exponents or supported packed experts.
        For 33..128 requests with expert_tile=32, compact_jobs removes idle
        projection blocks without reading any routing decisions on the host.
        With 17..128 rows, attn_tile=32 shares QKV+Z or sparse query
        weights across two stripes. Requires ordinary Rust projections.
        With 17..128 rows, rust_mixer shares both lossless or INT8
        residual projections. Each position keeps its 43 rounded partials.
        With 16..128 rows, rust_screen shares the W4 output index across
        panels of 16 or 32 rows. Full logits still use the lossless head.
        rust_vocab32 projects all 248,320 scores in groups of 32 requests.
        Both W4g32 and lossless accept 32, 64, 96 or 128 slots without screening.
        For W3 batch128 the grouped lexical update and fused residual norm
        are opt-in. They keep the single-request reduction order.
        """
        from .batch import Batch

        if self._expert_rows is not None:
            raise RuntimeError("Use serial generation during expert row reuse")
        return Batch(
            self,
            width,
            skip_idle=skip_idle,
            expert_tile=expert_tile,
            compact_jobs=compact_jobs,
            attn_tile=attn_tile,
            rust_screen=rust_screen,
            rust_mixer=rust_mixer,
            rust_vocab32=rust_vocab32,
            group_ple=group_ple,
            row_norm=row_norm,
            **({"interleaved": interleaved} if interleaved is not False else {}),
            **({"quad": quad} if quad is not False else {}),
            **({"group_qsa": group_qsa} if group_qsa is not False else {}),
            **(
                {"rust_group_qsa": rust_group_qsa}
                if rust_group_qsa is not False
                else {}
            ),
        )
