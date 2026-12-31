"""Compare other attention choices on the actual first cached query at every layer."""

from functools import cache
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.qwen4_moe import modeling_qwen4_moe as m

from experiment import differences, kernel


@cache
def compiled_flex():
    from torch.nn.attention.flex_attention import flex_attention

    def masked(q, k, v, mask, backend):
        def visibility(score, batch, head, qi, ki):
            return torch.where(mask[batch, 0, 0, ki], score, -float("inf"))

        return flex_attention(
            q,
            k,
            v,
            score_mod=visibility,
            scale=0.0625,
            enable_gqa=True,
            kernel_options={"BACKEND": backend},
        )

    return torch.compile(masked, fullgraph=True, dynamic=False)


def choices(module, query, key, value, mask, expected):
    """Hold the weights, input and set of visible positions fixed."""
    sdpa = torch.nn.functional.scaled_dot_product_attention
    head_shape = (1, 16, 1, 256)
    q = query.view(head_shape)
    if (
        mask.dtype != torch.bool
        or mask.shape != (1, 1, 1, key.size(2))
        or not kernel().integration.sdpa.eligible(q, key, value, mask)
        or not all(x.isfinite().all() for x in (query, key, value))
    ):
        raise RuntimeError("Expected a finite, masked, packed GB10 query")
    selected = mask.flatten().nonzero().flatten()
    short_k = key.index_select(2, selected)
    short_v = value.index_select(2, selected)
    all_visible = torch.ones_like(mask[..., : selected.numel()])
    bias = torch.zeros_like(mask, dtype=q.dtype).masked_fill_(~mask, -torch.inf)
    outputs = {"gb10": kernel().decode_attention(q, key, value, mask)}
    outputs["eager"] = m.eager_attention_forward(
        module, q, key, value, bias, scaling=module.scaling
    )[0]
    with sdpa_kernel(SDPBackend.MATH):
        outputs["math"] = sdpa(query, key, value, mask)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        outputs["repeat_kv"] = sdpa(
            q, key.repeat_interleave(8, 1), value.repeat_interleave(8, 1), mask
        )
        outputs["compact_efficient"] = sdpa(query, short_k, short_v, all_visible)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        outputs["compact_flash"] = sdpa(q, short_k, short_v, enable_gqa=True)
    # Distinguish an unavailable backend from a bit mismatch. Do not
    # substitute the default math backend for an unavailable cuDNN kernel.
    params = torch.backends.cuda.SDPAParams(query, key, value, mask, 0.0, False, False)
    available = torch.backends.cuda.can_use_cudnn_attention(params)
    if available:
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            outputs["cudnn"] = sdpa(query, key, value, mask)
    for name in ("TRITON", "TRITON_DECODE"):
        outputs[f"flex_{name.lower()}"] = compiled_flex()(q, key, value, mask, name)
    delta = {
        name: differences(expected, out.reshape_as(expected)).item()
        for name, out in outputs.items()
    }
    if delta["gb10"]:
        raise RuntimeError("Bit mismatch in the active kernel")
    return {
        "layer": module.layer_idx,
        "cudnn_available": available,
        "keys": key.size(2),
        "visible": selected.numel(),
        "bf16_elements": expected.numel(),
        "different_elements": delta,
    }


def compare(model, inputs, reference, generate):
    # Run an unmodified model and copy the ten original inputs. Compute all
    # alternative outputs afterwards. No candidate is ever used for generation.
    captures = []
    original = torch.nn.functional.scaled_dot_product_attention

    def observe(query, key, value, **kwargs):
        y = original(query, key, value, **kwargs)
        if query.shape == (1, 2, 8, 256):
            if kwargs["scale"] != 1 / 16 or kwargs["is_causal"] or kwargs["dropout_p"]:
                raise RuntimeError("Unexpected SDPA options")
            args = query, key, value, kwargs["attn_mask"], y
            captures.append(tuple(x.clone() for x in args))
        return y

    with patch.object(torch.nn.functional, "scaled_dot_product_attention", observe):
        ids, _ = generate(model, inputs, 2)
    layers = [
        layer.self_attn
        for layer in model.model.language_model.layers
        if hasattr(layer, "self_attn")
    ]
    if ids != reference[:2] or len(captures) != 10:
        raise RuntimeError("Could not recover ten unmodified calls")
    return [
        choices(module, *args) for module, args in zip(layers, captures, strict=True)
    ]
