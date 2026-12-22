"""Explicit, local Qwen4 integration. Routed experts and optional projections."""

from contextlib import ExitStack, contextmanager

import torch

from . import dense as linear
from . import front
from . import kernels as ops
from .checks import PROJECTIONS, qualify, supported
from .packing import pack


def _validate(layer):
    from transformers.integrations.moe import _default_apply_gate
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

    if not (
        type(layer) is Qwen4MoeTextExperts
        and not layer.training
        and not layer._is_expert_parallel
        and layer.has_gate
        and not layer.has_bias
        and not layer.has_post_expert_norm
        and not layer.is_transposed
        and layer._apply_gate.__func__ is _default_apply_gate
        and layer.config.hidden_act == "silu"
        and layer.config._experts_implementation == "auto"
        and layer.config.num_experts_per_tok == 8
    ):
        raise ValueError(
            "Expected the unmodified Qwen4 text experts in eval and auto mode"
        )
    device = layer.gate_up_proj.device
    for w, shape in zip((layer.gate_up_proj, layer.down_proj), PROJECTIONS):
        if not _tensor(w, torch.bfloat16, shape, device):
            raise ValueError("Expected contiguous BF16 Qwen4 expert projections")
    return device


def _tensor(x, dtype, shape, device):
    return (
        isinstance(x, torch.Tensor)
        and x.dtype == dtype
        and x.shape == shape
        and x.device == device
        and x.is_contiguous()
        and not x.is_neg()
    )


def _valid(x, ids, gates, device):
    n = x.size(0) if x.ndim == 2 else 0
    return (
        supported(device)
        and _tensor(x, torch.bfloat16, (n, 2048), device)
        and _tensor(ids, torch.int64, (n, 8), device)
        and _tensor(gates, torch.bfloat16, (n, 8), device)
        and n > 0
    )


def _mix(x, weights):
    return (x.view(-1, 8, 2048) * weights.unsqueeze(-1)).sum(1)


def _prefill(x, ids, gates, up, down, act):
    from transformers.integrations.moe import _unsort

    idx, plan = ops.schedule(ids)
    z = ops.grouped(x[idx // 8], up, plan)
    a, b = z.chunk(2, dim=-1)
    y = ops.grouped(act(a) * b, down, plan)
    return _mix(_unsort(y, idx), gates)


def _native(x, ids, gates, up, down, act):
    from transformers.integrations.moe import _unsort

    labels, idx = ids.flatten().sort()
    counts = torch.histc(labels.int(), bins=256, min=0, max=255)
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)

    def project(x, w):
        return torch.nn.functional.grouped_mm(
            x, ops.unpack(w).transpose(1, 2), offs=offsets
        )

    z = project(x[idx // 8], up)
    a, b = z.chunk(2, dim=-1)
    y = project(act(a) * b, down)
    return _mix(_unsort(y, idx), gates)


class PackedExperts(torch.nn.Module):
    """Inference only. Each projection is stored once, in compressed form."""

    def __init__(self, layer, up, down):
        super().__init__()
        self.up = up
        self.down = down
        self.act_fn = layer.act_fn
        self.config = layer.config
        self.eval()
        self._storage = self._signature()

    def _signature(self):
        # Reject conversion or replacement of packed buffers after preparation.
        return tuple(
            (
                w.bits,
                w.group,
                getattr(w, "trellis", False),
                getattr(w, "cyclic", False),
                w.shape,
                getattr(w, "fragment_words", False),
                getattr(w, "rust_w3", False),
                getattr(w, "rust_w2", False),
                getattr(w, "panel", False),
                w.signature()
                if type(w) is ops.mixed.Expert or getattr(w, "portable_split", False)
                else tuple(id(b) for b in w._buffers.values()),
                (
                    w.scheme,
                    w.h16_table,
                    w.h16_shared,
                    id(w.base),
                    tuple(id(b) for b in w.base._buffers.values()),
                    w.base.cyclic,
                    w.base.group,
                    getattr(w.base, "fragment_words", False),
                )
                if hasattr(w, "scheme")
                else None,
            )
            for w in (self.up, self.down)
        )

    def forward(self, hidden_states, top_k_index, top_k_weights):
        x, ids, gates = hidden_states, top_k_index, top_k_weights
        if getattr(self.up, "portable_split", False) or getattr(
            self.down, "portable_split", False
        ):
            raise RuntimeError("Call prepare_ before using a per-expert cache")
        if (
            self.training
            or self._storage != self._signature()
            or self.config._experts_implementation != "auto"
            or not _valid(x, ids, gates, self.up.low.device)
        ):
            raise RuntimeError(
                "Unsupported input or inference setting for packed Qwen4 experts"
            )
        if getattr(self.up, "progressive_prefix", False) or getattr(
            self.down, "progressive_prefix", False
        ):
            from . import nested

            return nested.routed(x, ids, gates, self.up, self.down, self.act_fn)
        if x.size(0) > 12:
            result = front.routed(x, ids, gates, self.up, self.down, self.act_fn)
            if result is not None:
                return result
        if x.size(0) > 8192:
            return _native(x, ids, gates, self.up, self.down, self.act_fn)
        if x.size(0) > 12:
            return _prefill(x, ids, gates, self.up, self.down, self.act_fn)
        route = (
            ids.flatten().sort()
            if x.size(0) >= 3
            and not (type(self.up) is type(self.down) is ops.mixed.Expert)
            and not (
                (getattr(self.up, "scheme", None) or getattr(self.down, "scheme", None))
                and getattr(self.up, "fragment_words", False)
                and getattr(self.down, "fragment_words", False)
            )
            else None
        )
        z = ops.project(x, self.up, ids, route)
        a, b = z.chunk(2, dim=-1)
        y = ops.project(self.act_fn(a) * b, self.down, ids, route)
        return _mix(y, gates)


def _blocks(model):
    if model.training:
        raise ValueError("Call model.eval() before preparing inference")
    blocks = [layer.mlp for layer in model.model.language_model.layers]
    if len(blocks) != 40 or len(set(map(id, blocks))) != 40:
        raise ValueError("Expected all 40 distinct Qwen4 decoder blocks")
    devices = {_validate(block.experts) for block in blocks}
    if len(devices) != 1:
        raise ValueError("Use a single GB10")
    return blocks, devices.pop()


def layout(bits):
    if not isinstance(bits, (int, list, tuple)):
        raise TypeError("Expected one width or a sequence of width pairs")
    plan = [(bits, bits)] * 40 if isinstance(bits, int) else list(bits)
    if len(plan) != 40 or any(
        not isinstance(pair, (list, tuple))
        or len(pair) != 2
        or any(type(b) is not int or b not in (2, 3, 4) for b in pair)
        for pair in plan
    ):
        raise ValueError("Expected W2, W3 or W4 for both projections of all 40 layers")
    return plan


@torch.no_grad()
def quantize_(
    model,
    bits,
    *,
    group=64,
    ple_bits=None,
    iterations=3,
    steps=8,
    starts=4,
    compact=False,
    dense=None,
):
    """Replace all routed experts on this model only. This conversion is lossy.

    Use a fresh model and reload the original checkpoint to undo. A scalar
    bit width or 40 explicit (gate_up, down) pairs are accepted. Conversion
    does not need an input batch or a tokenizer.
    """
    blocks, device = _blocks(model)
    plan = layout(bits)
    if any(
        "forward" in vars(b.experts)
        or b.experts._forward_hooks
        or b.experts._forward_pre_hooks
        for b in blocks
    ):
        raise ValueError("Convert before attaching hooks or other kernels")
    for width in sorted({b for pair in plan for b in pair}):
        qualify(device, width, group, compact)
    replacements = linear.prepare(model, dense, device)
    prepared = []
    for block, (up_bits, down_bits) in zip(blocks, plan):
        layer = block.experts
        options = {
            "group": group,
            "iterations": iterations,
            "steps": steps,
            "starts": starts,
            "compact": compact,
        }
        up = pack(layer.gate_up_proj, up_bits, **options)
        down = pack(layer.down_proj, down_bits, **options)
        prepared.append(PackedExperts(layer, up, down))
    if ple_bits is not None:
        from .embedding import pack_embedding, qualify_embedding

        qualify_embedding(device, ple_bits)
        ple = model.model.language_model.layers[1].ple.ple_embedding
        if type(ple.ngram_embedding) is not torch.nn.Embedding:
            raise ValueError("Expected dense Qwen4 n-gram table")
        table = pack_embedding(ple.ngram_embedding.weight, ple_bits, device)
    # No mutation of the original model until all 80 projections succeed.
    linear.install(model, dense, replacements)
    for block, experts in zip(blocks, prepared):
        block.experts = experts
    if ple_bits is not None:
        ple.ngram_embedding = table
    return model


@contextmanager
def _attach(layer, device):
    old = layer.forward
    overridden = "forward" in vars(layer)

    def forward(hidden_states, top_k_index, top_k_weights):
        x, ids, gates = hidden_states, top_k_index, top_k_weights
        if (
            12 < x.size(0) <= 8192
            and not layer.training
            and _valid(x, ids, gates, device)
            and _validate(layer) == device
        ):
            return _prefill(
                x, ids, gates, layer.gate_up_proj, layer.down_proj, layer.act_fn
            )
        return old(x, ids, gates)

    layer.forward = forward
    try:
        yield
    finally:
        if overridden:
            layer.forward = old
        else:
            del layer.forward


@contextmanager
def bf16_prefill(model):
    """Temporary full-precision grouped projections on the original weights."""
    blocks, device = _blocks(model)
    qualify(device, 16, 64)
    with ExitStack() as stack:
        for block in blocks:
            stack.enter_context(_attach(block.experts, device))
        yield model


def interleave_h16_(model, *, table=False, shared=False):
    """Pack only H16 experts for CUDA Rust. Save the portable cache first."""
    return interleave_experts_(model, rust_h16=True, h16_table=table, h16_shared=shared)


@torch.inference_mode(False)
@torch.no_grad()
def interleave_experts_(
    model,
    *,
    rust_experts=False,
    rust_paired_experts=False,
    rust_vector_experts=False,
    rust_h16=False,
    h16_table=False,
    h16_shared=False,
    rust_w3=False,
    rust_cyclic=False,
):
    """Convert low-bit experts to warp order after saving the portable cache."""
    layers = [mod for mod in model.modules() if type(mod) is PackedExperts]
    if model.training or len(layers) != 40:
        raise ValueError("Use all 40 packed Qwen4 decoder blocks in eval mode")
    if not all(
        type(value) is bool
        for value in (
            rust_experts,
            rust_paired_experts,
            rust_vector_experts,
            rust_h16,
            rust_w3,
            rust_cyclic,
        )
    ):
        raise ValueError("Use a boolean Rust expert selection")
    if type(h16_table) is not bool or (h16_table and not rust_h16):
        raise ValueError("The H16 table requires rust_h16=True")
    if type(h16_shared) is not bool or (h16_shared and (not rust_h16 or h16_table)):
        raise ValueError("Shared H16 requires Rust H16 without the Walsh table")
    signed = getattr(model, "_gb10_signed", None)
    if signed is not None:
        from . import signed_tables

        if any(
            (
                rust_experts,
                rust_paired_experts,
                rust_vector_experts,
                rust_h16,
                rust_w3,
                rust_cyclic,
            )
        ):
            raise ValueError("Signed experts already use their own CUDA Rust layout")
        signed_tables.validate(model, signed)
        return model
    mask = getattr(model, "_gb10_expert_mask", None)
    if mask is not None:
        from . import expert_store

        if any(
            (
                rust_experts,
                rust_paired_experts,
                rust_vector_experts,
                rust_cyclic,
                rust_h16,
                rust_w3,
            )
        ):
            raise ValueError("Per-expert W3/P4 already selects CUDA Rust")
        return expert_store.prepare(model, mask)
    if any(
        getattr(w, "microscale", False)
        for layer in layers
        for w in (layer.up, layer.down)
    ):
        from . import microscale

        if any(
            (
                rust_experts,
                rust_paired_experts,
                rust_vector_experts,
                rust_cyclic,
                rust_h16,
                rust_w3,
            )
        ):
            raise ValueError("Microscaled experts already select CUDA Rust")
        microscale.prepare(layers)
        return model
    rust_paired_experts = rust_paired_experts or rust_vector_experts
    rust_experts = rust_experts or rust_paired_experts
    if rust_cyclic and (rust_h16 or rust_w3):
        raise ValueError("Use rust_cyclic only with bare cyclic W2/W3 projections")
    if rust_w3 or rust_cyclic:
        from . import partial, w3

        mask = getattr(model, "_gb10_h16_mask", None)
        if rust_experts or rust_h16 != (mask is not None):
            raise ValueError(
                "Use Rust W3 with bare or partially corrected cyclic W3 experts"
            )
        # Check every layer before the first buffer is reordered.
        partial.validate(
            layers,
            (0,) * 40 if mask is None else partial.normalize(mask),
            portable=True,
            allow_w2=rust_cyclic,
        )
        for layer in layers:
            for w in (layer.up, layer.down):
                if not hasattr(w, "scheme"):
                    w3.validate(w, transformed=False, allow_w2=rust_cyclic)
    if rust_h16:
        from . import hproj, partial

        if rust_experts:
            raise ValueError("Do not mix H16 and lossless Rust options")
        mask = getattr(model, "_gb10_h16_mask", None)
        partial.validate(
            layers,
            (3,) * 40 if mask is None else partial.normalize(mask),
            portable=False,
        )
    if rust_experts:
        from . import exponent

        if not all(
            w.bits == 12 and w.shape == shape
            for layer in layers
            for w, shape in zip((layer.up, layer.down), PROJECTIONS, strict=True)
        ):
            raise ValueError("Rust experts require all original BF16 values")
        binding = exponent.qualify(
            layers[0].up.low.device,
            paired=rust_paired_experts,
            vectorized=rust_vector_experts,
        )
    for layer in layers:
        if layer._storage != layer._signature():
            raise ValueError("Use the original packed expert layout")
        for w in (layer.up, layer.down):
            if w.bits not in (2, 3, 4, 12):
                raise ValueError("Expected packed expert weights")
            qualify(
                w.low.device,
                w.bits,
                w.group,
                w.bits != 12 and w.scale.dtype == torch.int16,
                fragments=rust_h16 or not hasattr(w, "scheme"),
                h16_table=h16_table and hasattr(w, "scheme"),
                h16_shared=h16_shared and hasattr(w, "scheme"),
                rust_w3=(rust_w3 and not hasattr(w, "scheme"))
                or (rust_cyclic and w.bits == 3),
                rust_w2=rust_cyclic and w.bits == 2,
                scheme=getattr(w, "scheme", None),
                trellis=getattr(w, "trellis", False),
                cyclic=getattr(w, "cyclic", False),
            )
    for layer in layers:
        for attr in ("up", "down"):
            w = getattr(layer, attr)
            if rust_experts:
                # Replace one matrix at a time. Keep a single representation.
                setattr(
                    layer,
                    attr,
                    exponent.Exponents(
                        ops.unpack(w),
                        binding,
                        paired=rust_paired_experts,
                        vectorized=rust_vector_experts,
                    ),
                )
            elif rust_h16 and hasattr(w, "scheme"):
                hproj.transform(w, table=h16_table, shared=h16_shared)
            elif rust_w3 or rust_cyclic:
                w3.transform(w, allow_w2=rust_cyclic)
            elif not hasattr(w, "scheme"):
                (ops.loss_frag if w.bits == 12 else ops.fragments).transform(w)
        layer._storage = layer._signature()
    return model
