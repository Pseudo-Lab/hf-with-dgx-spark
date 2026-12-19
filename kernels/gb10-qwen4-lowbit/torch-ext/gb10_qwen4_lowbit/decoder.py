"""One private GB10 graph for a bounded greedy Qwen4 text stream."""

import os
from contextlib import ExitStack, contextmanager, nullcontext
from threading import get_ident

import torch

from . import route
from .checks import _CAPTURING, supported
from .dense import PackedLinear
from .model import PackedExperts, bf16_prefill
from .replay import _hooks, _same


class Decoder:
    """A single-stream decoder. Never reuses a user's prefix across requests."""

    def __init__(self, model, attention, capacity=2048, *, striped=False):
        self.model = model
        self.text = model.model.language_model
        self.attention = attention
        self.capacity = capacity
        self.device = self.text.embed_tokens.weight.device
        self.owner = get_ident()
        self.stream = torch.cuda.current_stream(self.device)
        self.closed = False
        self.busy = False
        self.position = torch.zeros(1, device=self.device, dtype=torch.long)
        self.token = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.table = self.text.layers[1].ple.ple_embedding
        self.cpu = self.table.ngram_embedding.weight.device.type == "cpu"
        if self.cpu:
            self.row = torch.empty(
                (1, 1, 2048), device=self.device, dtype=torch.bfloat16
            )
        self.rust_striped_k = self._captured_striped_k = striped
        layout = {"striped": True} if striped else {}
        self.prefixes = {
            i: attention.bounded.Prefix(self.device, capacity, **layout)
            for i, layer in enumerate(self.text.layers)
            if layer.layer_type == "indexed_attention"
        }
        self.eos = torch.tensor([248044, 248046], device=self.device, dtype=torch.long)
        self._capture()
        self.modules = tuple(self.model.modules())
        self.children = tuple(
            (m._modules, k, v) for m in self.modules for k, v in m._modules.items()
        )
        self.tensors = tuple(
            (d, k, v, v.data_ptr(), None if v.is_inference() else v._version)
            for m in self.modules
            for d in (m._parameters, m._buffers)
            for k, v in d.items()
            if v is not None
        )
        self.methods = tuple((m, vars(m).get("forward")) for m in self.modules)

    def _ready(self):
        # A CUDA graph holds device addresses. Guard their owners and numeric
        # dispatch once per request. The caller must not modify an active model.
        return (
            supported(self.device)
            and self.rust_striped_k is self._captured_striped_k
            and all(
                getattr(p, "striped", False) is self._captured_striped_k
                for p in self.prefixes.values()
            )
            and torch.is_inference_mode_enabled()
            and os.environ.get("TRANSFORMERS_SDPA_FORCE_GQA") != "1"
            and self.text.config._attn_implementation == "sdpa"
            and self.text.config._experts_implementation == "auto"
            and not _hooks(self.modules)
            and not any(
                m.training or vars(m).get("forward") is not method
                for m, method in self.methods
            )
            and not any(d.get(k) is not v for d, k, v in self.children)
            and not any(
                d.get(k) is not v
                or v.data_ptr() != ptr
                or (stamp is not None and v._version != stamp)
                for d, k, v, ptr, stamp in self.tensors
            )
        )

    def _prefill(self, ids, *, cache=None):
        n = ids.size(1)
        return self.model(
            input_ids=ids,
            cache=cache,
            position_ids=torch.arange(n, device=self.device)[None, :],
            attention_mask=torch.ones_like(ids),
            return_dict=True,
            use_cache=True,
            logits_to_keep=1,
        )

    def _load(self, cache, n):
        for i, layer in enumerate(cache.layers):
            if i in self.prefixes:
                self.prefixes[i].reset(layer)
                continue
            for state in range(3 if i == 1 else 1):
                self.private.get_conv_state(i, state).copy_(
                    cache.get_conv_state(i, state)
                )
            self.private.get_recurrent_state(i).copy_(cache.get_recurrent_state(i))
            self.private.layers[i].cumulative_length_linear.copy_(
                layer.cumulative_length_linear
            )
        self.position.fill_(n)
        self.length = n

    def _body(self):
        x = self.text.embed_tokens(self.token)
        angles = self.text.rotary_emb(x, self.position.reshape(1, 1, 1))
        counts = torch.stack((self.position, self.position + 1), dim=-1)
        group = self.position >> 2
        x = x.repeat(1, 1, 4)
        for i, layer in enumerate(self.text.layers):
            if i not in self.prefixes:
                x = layer(
                    x,
                    position_embeddings=angles,
                    cache=self.private,
                    ple_input_ids=self.token,
                )
                continue
            y, residual, factors = layer.attn_hyper_connection(x)
            y = self.prefixes[i].append(
                layer.self_attn, y, angles, self.position, counts, group
            )
            x = residual + (y.unsqueeze(-2) * factors.unsqueeze(-1)).flatten(-2)
            y, residual, factors = layer.mlp_hyper_connection(x)
            y = layer.mlp(y)
            x = residual + (y.unsqueeze(-2) * factors.unsqueeze(-1)).flatten(-2)
        logits = self.model.lm_head(self.text.hyper_connection_mixer(x))
        self.position.add_(1)
        return logits

    def _capture(self):
        # Synthetic only. A CPU PLE lookup cannot be captured. Stage just its
        # 1 x 2048 result when the original file-backed BF16 table is used.
        ids = (torch.arange(17, device=self.device) * 321 + 241).view(1, -1)
        self.private = self._prefill(ids).cache
        initial = self._prefill(ids).cache
        self.token.fill_(121)
        self._load(initial, ids.size(1))
        if self.cpu:
            self.row.copy_(self.table(self.token, self.private))
        ref = self.model(
            input_ids=self.token,
            position_ids=self.position.view(1, 1),
            cache=initial,
            attention_mask=torch.ones((1, 18), device=self.device, dtype=torch.long),
            return_dict=True,
            use_cache=True,
            logits_to_keep=1,
        )
        stage = (
            self.attention.integration._replace(
                self.table, lambda old, *a, **k: self.row
            )
            if self.cpu
            else nullcontext()
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(self.stream)
        with stage, torch.cuda.stream(stream):
            for _ in range(2):
                self._body()
        self.stream.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        stage = (
            self.attention.integration._replace(
                self.table, lambda old, *a, **k: self.row
            )
            if self.cpu
            else nullcontext()
        )
        mark = _CAPTURING.set(True)
        try:
            with stage, torch.cuda.graph(self.graph, stream=stream):
                self.logits = self._body()
        finally:
            _CAPTURING.reset(mark)
        self._load(self._prefill(ids).cache, 17)
        actual = self._step(self.token)
        if not _same(actual, ref.logits):
            raise RuntimeError("Static Qwen4 replay changed synthetic logits")
        for name, a, b in self._views(ref.cache):
            if a.shape != b.shape or a.dtype != b.dtype or not _same(a, b):
                raise RuntimeError(f"Static Qwen4 replay changed {name}")

    def _views(self, cache):
        for i, layer in enumerate(cache.layers):
            if i in self.prefixes:
                buf = self.prefixes[i]
                # Independent batch slots also borrow this method. A slot has
                # ordinary Prefix storage and no decoder-level layout flag.
                keys = (
                    buf.read_keys(self.length)
                    if getattr(buf, "striped", False)
                    else buf.keys[:, :, : self.length]
                )
                yield "keys", keys, layer.keys
                yield "values", buf.values[:, :, : self.length], layer.values
                yield (
                    "groups",
                    buf.groups[:, : (self.length + 3) // 4],
                    layer.compressed_states["indexer"],
                )
                yield "tail", buf.tail, layer.compression_tails["indexer"]
            else:
                for state in range(3 if i == 1 else 1):
                    yield (
                        "conv",
                        self.private.get_conv_state(i, state),
                        cache.get_conv_state(i, state),
                    )
                yield (
                    "recurrent",
                    self.private.get_recurrent_state(i),
                    cache.get_recurrent_state(i),
                )
                yield (
                    "length",
                    self.private.layers[i].cumulative_length_linear.view(1),
                    layer.cumulative_length_linear.view(1),
                )

    def _step(self, token):
        if self.length >= self.capacity:
            raise ValueError("Maximum prefix length exceeded")
        self.token.copy_(token)
        if self.cpu:
            self.row.copy_(self.table(self.token, self.private))
        self.graph.replay()
        self.length += 1
        return self.logits

    def generate(
        self,
        ids,
        count,
        *,
        fixed=False,
        streamer=None,
        output_logits=False,
        replay=None,
    ):
        if (
            self.closed
            or self.busy
            or get_ident() != self.owner
            or self.stream != torch.cuda.current_stream(self.device)
        ):
            raise RuntimeError(
                "A decoder belongs to one active context, thread and CUDA stream"
            )
        if not self._ready():
            raise RuntimeError("The captured model or its inference settings changed")
        if (
            ids.ndim != 2
            or ids.shape[0] != 1
            or ids.size(1) < 1
            or ids.dtype != torch.int64
            or not ids.is_contiguous()
            or ids.device != self.device
            or type(count) is not int
            or count <= 0
            or ids.size(1) + count - 1 > self.capacity
        ):
            raise ValueError(
                f"Use one unpadded prompt and at most {self.capacity} cached positions"
            )
        if ids.is_neg() or not bool(((ids >= 0) & (ids < 248320)).all()):
            raise ValueError("Token ID outside the Qwen4 vocabulary")
        if replay is not None and (
            not fixed
            or len(replay) != count
            or any(type(i) is not int or not 0 <= i < 248320 for i in replay)
        ):
            raise ValueError("Expected fixed-length token IDs")
        self.busy = True
        try:
            return self._generate(ids, count, fixed, streamer, output_logits, replay)
        finally:
            self.busy = False

    def _generate(self, ids, count, fixed, streamer, output_logits, replay):
        if streamer:
            streamer.put(ids.cpu())
        out = self._prefill(ids)
        logits = out.logits
        outputs = []
        token = self.token
        saved = []
        for i in range(count):
            if i == 1:
                self._load(out.cache, ids.size(1))
                del out
            if i:
                logits = self._step(token)
            if output_logits:
                saved.append(logits.clone())
            scores = logits[:, -1].float()
            if fixed:
                scores.index_fill_(1, self.eos, -float("inf"))
            token = scores.argmax(-1, keepdim=True)
            if replay is not None:
                token.fill_(replay[i])
            item = token.cpu()
            outputs.append(item.item())
            if streamer:
                streamer.put(item.view(-1))
            if not fixed and outputs[-1] in (248044, 248046):
                break
        if streamer:
            streamer.end()
        return outputs, saved


def _norm(original, rms, hidden_states, gate):
    layer = original.__self__
    return rms.rms_norm_gated_gb10(
        hidden_states, gate, layer.weight, layer.variance_epsilon, layer.activation
    )


def _install_norm(layers, stack, attention, rms):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRMSNormGated,
    )

    for layer in layers:
        if layer.layer_type == "linear_attention":
            norm = layer.linear_attn.norm
            if not (
                type(norm) is Qwen4MoeTextRMSNormGated
                and "forward" not in vars(norm)
                and norm.activation == "sigmoid"
                and norm.variance_epsilon == 1e-6
                and norm.weight.shape == (128,)
            ):
                raise ValueError("Unexpected Qwen4 gated normalization")
            stack.enter_context(attention.integration._replace(norm, _norm, rms))


@contextmanager
def decoder(
    model,
    attention,
    *,
    rms=None,
    router=False,
    accelerated=False,
    draft=None,
    capacity=2048,
    screen_head=False,
    screen_bits=5,
    native_head=False,
    retain_prefill=False,
    rust_gate_kv=False,
    rust_ple=False,
    rust_striped_k=False,
    rust_delta=False,
    rust_int8=False,
    rust_short_mixer=False,
    rust_byte_attn=False,
    rust_dual_attn=False,
    window_limit=0,
):
    """Prepare a single-stream greedy decoder. Dispatch is local to this model.

    For accelerated replay use prepare_ before entering. An optional local
    proposal model is used only to predict IDs. Every committed score and
    every returned ID comes from the target or its explicit replay input.
    retain_prefill keeps the BF16 matrices of the dense prompt projections
    resident during the context. It never caches prompts or hidden states.
    rust_striped_k stores each private ranked key in the CUDA Rust lane
    order. It requires a matching attention package and capacity above 2048.
    rust_short_mixer uses the Rust 1..16-row residual projections for
    ordinary single steps and short verification graphs. Longer linked
    blocks and independent request batches have a separate rust_mixer switch.
    rust_byte_attn uses the existing INT8 lane weights at 1..8 positions.
    rust_int8 packs private 16-byte reads for QKV + Z and both attention outputs.
    rust_dual_attn pairs neighboring INT8 output channels at selected widths.
    rust_delta packs 30 pairs of DeltaNet projections for 16-byte loads.
    window_limit=8, 12 or 16 uses buffered exact Rust verification for
    proposals of 2..8 or 16 positions inside attention.rust_window().
    Larger linked blocks commit the pending state before verification.
    rust_ple evaluates a causal lexical window with a CUDA Rust hash and
    dilated residual. The prompt and independent batch path stay unchanged.
    rust_gate_kv packs a private copy of shared gate, up, router, attention
    key, value and index weights for the lifetime of the accelerated decoder.
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeForConditionalGeneration,
    )

    if (
        type(model) is not Qwen4MoeForConditionalGeneration
        or model.training
        or not torch.is_inference_mode_enabled()
        or not supported(model.model.language_model.embed_tokens.weight.device)
        or os.environ.get("TRANSFORMERS_SDPA_FORCE_GQA") == "1"
        or _hooks(model.modules())
    ):
        raise ValueError(
            "Use the standard GB10 Qwen4 model, streaming BF16 or packed, without hooks"
        )
    if (
        type(capacity) is not int
        or capacity not in (2048, 4096, 8192, 16384, 32768)
        or (capacity > 2048 and not accelerated)
    ):
        raise ValueError(
            "Use 2048 positions, or 4096/8192/16384/32768 on the accelerated path"
        )
    if capacity > 2048 and capacity not in getattr(attention.bounded, "CAPACITIES", ()):
        raise ValueError("Use a matching build of GB10 Qwen4 attention")
    if (
        type(window_limit) is not int
        or window_limit not in (0, 8, 12, 16)
        or (
            window_limit
            and (
                not accelerated
                or draft is None
                or not hasattr(attention.window.verify, "_Flexible")
            )
        )
    ):
        raise ValueError("Use a buffered draft decoder with matching GB10 attention")
    if type(rust_striped_k) is not bool or (
        rust_striped_k
        and (capacity <= 2048 or not hasattr(attention.bounded.Prefix, "read_keys"))
    ):
        raise ValueError("Striped K requires ranked GB10 attention with read_keys")
    if type(rust_short_mixer) is not bool or (rust_short_mixer and not accelerated):
        raise ValueError("Rust short mixer requires accelerated=True")
    if type(rust_byte_attn) is not bool or (
        rust_byte_attn and (not accelerated or rust_int8)
    ):
        raise ValueError("Byte attention requires accelerated=True and rust_int8=False")
    if type(rust_dual_attn) is not bool or (rust_dual_attn and not rust_int8):
        raise ValueError("Paired attention requires rust_int8=True")
    if type(rust_int8) is not bool or (rust_int8 and not accelerated):
        raise ValueError("Rust INT8 attention requires accelerated=True")
    if type(rust_delta) is not bool or (rust_delta and not accelerated):
        raise ValueError("Rust DeltaNet requires accelerated=True")
    if type(rust_ple) is not bool or (rust_ple and not accelerated):
        raise ValueError("Rust PLE requires accelerated=True")
    if type(rust_gate_kv) is not bool or (rust_gate_kv and not accelerated):
        raise ValueError("Rust gate and K/V projections require accelerated=True")
    if type(retain_prefill) is not bool or (retain_prefill and not accelerated):
        raise ValueError("Retaining BF16 prefill weights requires accelerated=True")
    if (
        type(screen_bits) is not int
        or screen_bits not in (4, 5)
        or (screen_bits == 4 and not screen_head)
    ):
        raise ValueError("Use a 4- or 5-bit index with screen_head=True")
    if type(native_head) is not bool or (
        native_head and not (screen_head and screen_bits == 4)
    ):
        raise ValueError("Native W4 screening requires screen_head and screen_bits=4")
    if type(screen_head) is not bool or (screen_head and not accelerated):
        raise ValueError("Screening requires the accelerated decoder")
    layers = model.model.language_model.layers
    packed = type(layers[0].mlp.experts) is PackedExperts
    with (
        attention.optimize(model, packed_linear=PackedLinear),
        ExitStack() as stack,
        nullcontext() if packed else bf16_prefill(model),
    ):
        if len(layers) != 40 or [
            i for i, l in enumerate(layers) if l.ple is not None
        ] != [1]:
            raise ValueError("Unexpected PLE or decoder layout")
        for i, layer in enumerate(layers):
            kind = "linear_attention" if i % 4 != 3 else "indexed_attention"
            if (
                layer.layer_type != kind
                or (layer.mlp.experts.config._experts_implementation != "auto")
                or (type(layer.mlp.experts) is PackedExperts) != packed
            ):
                raise ValueError(
                    "Expected the pinned Qwen4 expert and attention layout"
                )
            if kind == "linear_attention":
                if (
                    getattr(layer.linear_attn.forward, "_gb10_target", None)
                    is not attention.integration.step.decode
                ):
                    raise ValueError("Expected the verified GatedDeltaNet path")
            elif (
                getattr(layer.self_attn.forward, "_gb10_target", None)
                is not attention.integration._attention
                or layer.self_attn.config._attn_implementation != "sdpa"
            ):
                raise ValueError("Expected the verified QSA path")
        if router:
            route.install(layers, stack, attention)
        if rms is not None:
            _install_norm(layers, stack, attention, rms)
        if accelerated:
            from .stream import Stream

            if not (packed and router and rms is not None):
                raise ValueError(
                    "Use prepare_, rms and router=True for accelerated replay"
                )
            runner = Stream(
                model,
                attention,
                draft,
                stack,
                capacity,
                screen_head,
                retain_prefill,
                screen_bits,
                rust_gate_kv,
                rust_ple,
                rust_striped_k,
                rust_delta,
                rust_int8,
                rust_short_mixer,
                rust_byte_attn,
                rust_dual_attn,
                native_head,
                window_limit=window_limit,
            )
        elif draft is not None:
            raise ValueError("Draft decoding requires accelerated=True")
        else:
            runner = Decoder(model, attention)
        try:
            yield runner
        finally:
            runner.closed = True
            if rust_int8:
                runner.signed = runner._captured_signed = None
            if rust_gate_kv:
                runner.gate_kv = runner._captured_tables = None
            # Drop tensor guards before the stack removes the temporary buffers.
            if retain_prefill:
                runner.tensors = ()
