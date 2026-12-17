"""Opt-in, instance-local adapters for Transformers 5.27.1 Qwen4 text models."""

import math
import os
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import partial
from importlib.util import find_spec
from types import MethodType

import torch

from . import (
    anchor,
    conv,
    delta,
    experts,
    gates,
    membership,
    norm,
    prefill,
    prompt,
    qsa,
    sdpa,
    step,
    triangle,
)
from .runtime import BATCHES, supported, tensor

FEATURES = frozenset(
    (
        "recurrent",
        "qsa",
        "rope",
        "residual",
        "prefill",
        "conv",
        "gates",
        "experts",
        "sdpa",
    )
)


def _eligible(x, position_embeddings, mask, cache, kwargs):
    from transformers.cache_utils import DynamicCache

    if (
        x.ndim != 3
        or x.size(0) not in BATCHES
        or x.shape[-1] != 2048
        or x.dtype != torch.bfloat16
        or not supported(x)
        or not (1 <= x.size(0) * x.size(1) <= (32768 if x.size(0) == 1 else 8192))
        or any(
            kwargs.get(k) is not None
            for k in ("cu_seq_lens_q", "cu_seqlens", "seq_idx", "past_key_values")
        )
        or (cache is not None and type(cache) is not DynamicCache)
        or not isinstance(position_embeddings, (tuple, list))
        or len(position_embeddings) != 2
        or mask is None
        or mask.ndim != 2
        or mask.size(0) != x.size(0)
        or mask.dtype != torch.int64
        or not mask.is_contiguous()
        or mask.device != x.device
        or mask.is_neg()
        or not x.size(1) < mask.size(1) <= 1048577
    ):
        return False
    return all(
        isinstance(a, torch.Tensor)
        and a.ndim == 3
        and a.size(0) in (1, x.size(0))
        and tensor(a, x.device, torch.bfloat16, (a.size(0), x.size(1), 64))
        for a in position_embeddings
    )


def _rotated(layer, x, cos, sin, transpose, fast):
    if fast and (
        layer.eps == 1e-6
        and layer.group_size is None
        and tensor(layer.weight, x.device, torch.bfloat16, (x.size(-1),))
        and x.stride(-1) == 1
        and x.stride(1) * x.size(1) < 2**31
        and (x.size(0) == 1 or x.stride(0) * x.size(0) < 2**31)
        and cos.shape == sin.shape
        and cos.stride() == sin.stride()
        and x.dtype == torch.bfloat16
        and not x.is_neg()
    ):
        return norm._rotary(x, layer.weight, cos, sin, transpose)
    from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

    y = layer(x)
    return apply_rotary_pos_emb(
        y.transpose(1, 2) if transpose else y,
        cos=cos,
        sin=sin,
        unsqueeze_dim=1 if transpose else 2,
    )


def _indexer(
    original,
    features,
    hidden_states,
    position_embeddings,
    attention_mask,
    cache=None,
    **kwargs,
):
    layer = original.__self__
    if layer.training or not _eligible(
        hidden_states, position_embeddings, attention_mask, cache, kwargs
    ):
        return original(
            hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs
        )
    return _index_path(
        layer,
        features,
        hidden_states,
        position_embeddings,
        attention_mask,
        cache,
        kwargs,
        False,
    )


# Local observation for reproducible, paired prefill probes. CUDA graph
# replay and indexed decoding are unchanged by this context.
_observe = ContextVar("_observe", default=None)


@contextmanager
def _prefix_calls(*, ordered=False):
    calls = []
    token = _observe.set((ordered, calls))
    try:
        yield calls
    finally:
        _observe.reset(token)


def _index_path(
    layer,
    features,
    hidden_states,
    position_embeddings,
    attention_mask,
    cache,
    kwargs,
    mask_only,
):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

    fast = "qsa" in features
    rotary = "rope" in features
    mask = attention_mask
    batch, tokens, _ = hidden_states.shape
    cos, sin = position_embeddings
    qk = layer.index_qk_proj(hidden_states)
    q, k = qk.split((512, 128), -1)
    delay_query = mask_only and tokens <= 2048
    if not delay_query:
        q = _rotated(
            layer.q_layernorm, q.view(batch, tokens, 4, 128), cos, sin, False, rotary
        )
    states = torch.cat((k, cos.expand(batch, -1, -1), sin.expand(batch, -1, -1)), -1)
    tail = None if cache is None else cache.get_compression_tail(layer.layer_idx)
    if fast and (tail is None or tensor(tail, k.device, k.dtype, (batch, 4, 256))):
        groups, tail = qsa._compress(states, mask, tail)
    else:
        groups, tail = m.prepare_compression_groups(
            states, mask, group_size=4, tail=tail, **kwargs
        )
    # The first angle of each 4-token group is retained for the compressed key.
    keys, c, s = groups.split((128, 64, 64), -1)
    pooled = keys.float().mean(2).to(k.dtype)
    k = _rotated(
        layer.k_layernorm, pooled.unsqueeze(2), c[:, :, 0], s[:, :, 0], False, rotary
    ).squeeze(2)
    if cache is not None:
        k = cache.update_compressed_states(
            k, layer.layer_idx, mask, tokens, group_size=4, tail=tail, groups=groups
        )
    if mask_only and k.shape[1] <= 512:
        # ReLU scores can be finite, +inf or NaN, never the -inf sentinel.
        # The top-k contains every valid group. Only the mask is observable
        # here, while direct indexer calls retain PyTorch's ordered indices.
        return qsa._unpruned(mask, tokens, k.shape[1])
    if delay_query:
        q = _rotated(
            layer.q_layernorm, q.view(batch, tokens, 4, 128), cos, sin, False, rotary
        )
    observer = _observe.get() if tokens > 2048 else None
    rust = mask_only and fast and tokens > 2048 and not (observer and observer[0])
    if rust:
        compact = triangle.select(q, k, mask)
        if compact is not None:
            if observer:
                observer[1].append("triangle")
            return compact
    scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))
    if (
        fast
        and batch == 1
        and 2048 < tokens <= 32768
        and tokens + 1 == mask.size(-1)
        and scores.dtype == torch.float32
        and scores.is_contiguous()
        and scores.numel() < 2**31
        and scores.size(-2) == 4
        and 512 <= scores.size(-1) <= 8192
    ):
        if rust:
            compact = membership.prefix(scores, mask)
            if compact is not None:
                if observer:
                    observer[1].append("membership")
                return compact
        if observer:
            observer[1].append("ordered")
        return qsa._from_heads(scores, mask)
    scores = scores.relu().sum(-2) / math.sqrt(128)
    if fast and scores.is_contiguous() and scores.numel() < 2**29:
        return qsa._select(scores, mask)
    return m.select_compression_indices(scores, mask, 2048, group_size=4, **kwargs)


def _mask_only(ix):
    scope = torch.nn.modules.module
    return (
        getattr(ix.forward, "_gb10_target", None) is _indexer
        and not ix.training
        and not scope._global_forward_hooks
        and not scope._global_forward_pre_hooks
        and not any(
            m._forward_hooks or m._forward_pre_hooks or hasattr(m, "_hf_hook")
            for m in ix.modules()
        )
    )


def _attention(
    original,
    features,
    hidden_states,
    position_embeddings,
    attention_mask=None,
    cache=None,
    **kwargs,
):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

    layer = original.__self__
    if (
        layer.training
        or layer.config._attn_implementation != "sdpa"
        or not _eligible(
            hidden_states,
            position_embeddings,
            attention_mask,
            cache,
            kwargs,
        )
    ):
        return original(
            hidden_states,
            position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )
    batch, tokens, _ = hidden_states.shape
    cos, sin = position_embeddings
    q, gate = layer.q_proj(hidden_states).view(batch, tokens, 16, 512).chunk(2, -1)
    k = layer.k_proj(hidden_states).view(batch, tokens, 2, 256)
    if "rope" in features:
        q = _rotated(layer.q_norm, q, cos, sin, True, True)
        k = _rotated(layer.k_norm, k, cos, sin, True, True)
    else:
        q, k = m.apply_rotary_pos_emb(
            layer.q_norm(q).transpose(1, 2), layer.k_norm(k).transpose(1, 2), cos, sin
        )
    v = layer.v_proj(hidden_states).view(batch, tokens, 2, 256).transpose(1, 2)
    if cache is not None:
        k, v = cache.update(k, v, layer.layer_idx, kwargs=kwargs)
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    interface = m.ALL_ATTENTION_FUNCTIONS.get_interface(
        "sdpa", m.eager_attention_forward
    )
    specialize = (
        "sdpa" in features
        and interface is sdpa_attention_forward
        and layer.scaling == 0.0625
        and layer.num_key_value_groups == 8
        and not kwargs.get("output_attentions")
        and kwargs.get("softcap") is None
        and kwargs.get("position_bias") is None
        and os.environ.get("TRANSFORMERS_SDPA_FORCE_GQA") != "1"
    )
    n = k.size(-2)
    mask_only = (
        "qsa" in features
        and specialize
        and (n <= 2048 or (batch == 1 and tokens == n <= 32768))
        and n == attention_mask.shape[-1] - 1
        and _mask_only(layer.indexer)
    )
    if mask_only:
        selected = _index_path(
            layer.indexer,
            features,
            hidden_states,
            position_embeddings,
            attention_mask,
            cache,
            kwargs,
            True,
        )
    else:
        selected = layer.indexer(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )
    from . import passage

    prefix = (
        specialize
        and tokens == n
        and tokens > 2048
        and batch == 1
        and "qsa" in features
        and _mask_only(layer.indexer)
        and passage.eligible(q, k, v, selected)
    )
    if prefix:
        mask = None
        indices = selected
    elif isinstance(selected, membership.Membership):
        indices = None
        mask = selected.expand(0, n, n)
    elif mask_only and selected.dtype == torch.bool:
        indices = None
        mask = selected
    else:
        indices = selected
        if (
            "qsa" in features
            and n * batch * tokens < 2**31
            and tensor(indices, k.device, torch.int32, (batch, tokens, 2051))
        ):
            mask = qsa._selection_mask(indices, n)
        else:
            mask = m.build_attention_mask_from_topk(layer.config, indices, q, n)
    if prefix:
        if anchor._active.get() is None:
            result = prompt.attend(q, k, v, indices)
        else:
            result = prompt.attend(q, k, v, indices, layer=layer.layer_idx)
        weights = None
        if result is None:
            result = passage.prefill(q, k, v, indices)
    elif specialize and tokens == 1 and sdpa.eligible(q, k, v, mask):
        result, weights = sdpa._decode(q, k, v, mask), None
    elif specialize and batch == 1 and tokens > 1 and sdpa.can_share(q, k, v, mask):
        result, weights = sdpa._shared(q, k, v, mask), None
    else:
        result, weights = interface(
            layer,
            q,
            k,
            v,
            mask,
            dropout=0.0,
            scaling=layer.scaling,
            indices=indices,
            **kwargs,
        )
    if "gates" in features:
        result = gates.attention_output(result, gate)
    else:
        result = (
            result.reshape(batch, tokens, -1).contiguous()
            * gate.reshape(batch, tokens, -1).sigmoid()
        )
    return layer.o_proj(result), weights


@contextmanager
def _replace(layer, fn, *bound):
    original = layer.forward
    had_forward = "forward" in layer.__dict__

    def forward(self, *args, **kwargs):
        return fn(original, *bound, *args, **kwargs)

    forward._gb10_target = fn
    layer.forward = MethodType(forward, layer)
    try:
        yield
    finally:
        if had_forward:
            layer.forward = original
        else:
            del layer.forward


@contextmanager
def optimize(model, features=FEATURES, *, graphs=False, packed_linear=None):
    """Temporarily select the GB10 kernels on one eval model, never process-wide."""
    import transformers

    # The caller can explicitly opt in to an equivalent, BF16-output linear class.
    features = frozenset(features)
    if not features <= FEATURES:
        raise ValueError(f"Unknown features: {features - FEATURES}")
    if graphs and features != FEATURES:
        raise ValueError("Graph replay requires the full feature set")
    if transformers.__version__ != "5.27.1" or not features:
        yield model
        return
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

    linear = {
        "recurrent": (("fused_recurrent_gated_delta_rule", delta.recurrent),),
        "prefill": (("chunk_gated_delta_rule", prefill.prefill),),
        "conv": (
            ("causal_conv1d_fn", conv.causal),
            ("causal_conv1d_update", conv.decode),
        ),
    }
    # Compare against the built-in Transformers references only. External
    # FLA / causal-conv1d extensions have their own numerical conventions.
    if find_spec("fla") is not None:
        linear.pop("recurrent")
        linear.pop("prefill")
    if find_spec("causal_conv1d") is not None:
        linear.pop("conv")
    with ExitStack() as stack:
        for layer in model.modules():
            if layer.training:
                continue
            if type(layer) is m.Qwen4MoeTextGatedDeltaNet:
                targets = getattr(layer, "_kernel_funcs", {})
                if (
                    {"conv", "recurrent"} <= features
                    and "conv" in linear
                    and "recurrent" in linear
                    and "forward" not in vars(layer)
                    and step.standard(layer, packed_linear)
                ):
                    factors = step.decay.coefficients(layer)
                    if factors is not None:
                        stack.enter_context(_replace(layer, step.decode, factors))
                for feature, functions in linear.items():
                    if feature not in features:
                        continue
                    for name, fn in functions:
                        if name not in targets:
                            continue
                        target = targets[name]
                        if (
                            isinstance(target, torch.nn.Module)
                            and "forward" not in vars(target)
                            and type(target).__module__ == m.__name__
                        ):
                            impl = fn
                            if feature == "prefill":
                                impl = partial(
                                    fn, _slot=getattr(layer, "layer_idx", None)
                                )
                            stack.enter_context(_replace(target, impl))
            if type(layer) is m.Qwen4MoeTextAttention and features.intersection(
                ("qsa", "rope", "gates", "sdpa")
            ):
                ix = layer.indexer
                if (
                    type(ix) is m.Qwen4MoeTextQSAIndexer
                    and layer.config.hidden_size == 2048
                    and all(
                        step._projection(p, packed_linear)
                        for p in (
                            layer.q_proj,
                            layer.k_proj,
                            layer.v_proj,
                            layer.o_proj,
                            ix.index_qk_proj,
                        )
                    )
                    and (
                        layer.config.num_attention_heads,
                        layer.config.num_key_value_heads,
                        layer.head_dim,
                        ix.index_n_heads,
                        ix.index_kv_heads,
                        ix.index_head_dim,
                        ix.token_budget,
                        ix.compress_ratio,
                    )
                    == (16, 2, 256, 4, 1, 128, 2048, 4)
                ):
                    stack.enter_context(_replace(layer, _attention, features))
                    stack.enter_context(_replace(ix, _indexer, features))
            if type(layer) is m.Qwen4MoeTextGatedResidual and "residual" in features:
                stack.enter_context(_replace(layer.hc_norm, norm.rms))
            if (
                type(layer) is m.Qwen4MoeTextGatedResidual
                and "gates" in features
                and (layer.hc_count, layer.hidden_size) == (4, 2048)
            ):
                stack.enter_context(_replace(layer, gates.residual))
            if (
                type(layer) is m.Qwen4MoeTextSparseMoeBlock
                and "experts" in features
                and type(layer.experts) is m.Qwen4MoeTextExperts
            ):
                stack.enter_context(_replace(layer.experts, experts.experts))
            if type(layer) is m.Qwen4MoeTextPLELayer and "residual" in features:
                for name in ("norm_key", "norm_query", "norm_conv"):
                    stack.enter_context(_replace(getattr(layer, name), norm.rms))
        if graphs:
            from .graphs import install

            install(model, _replace, stack)
        yield model
