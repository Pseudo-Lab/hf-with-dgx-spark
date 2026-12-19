"""One cached token in the stock Qwen4 DeltaNet. Other calls retain the reference."""

import torch

from . import conv, decay, delta
from .runtime import BATCHES, supported, tensor
from .tables import lookup

_BYPASSED = (
    "causal_conv1d_forward",
    "causal_conv1d_update",
    "fused_recurrent_gated_delta_rule",
)


def _observable(layer):
    scope = torch.nn.modules.module
    return (
        scope._global_forward_hooks
        or scope._global_forward_pre_hooks
        or any(
            m._forward_hooks or m._forward_pre_hooks
            for m in (layer._kernel_funcs[name] for name in _BYPASSED)
        )
    )


def _projection(layer, packed_linear=None):
    return (
        type(layer) is torch.nn.Linear and layer.weight.dtype == torch.bfloat16
    ) or (packed_linear is not None and type(layer) is packed_linear)


def standard(layer, packed_linear=None):
    """Check static geometry at installation rather than on every token."""
    targets = getattr(layer, "_kernel_funcs", {})
    return (
        all(
            name in targets
            and isinstance(targets[name], torch.nn.Module)
            and type(targets[name]).__module__ == type(layer).__module__
            and "forward" not in vars(targets[name])
            and not hasattr(targets[name], "_hf_hook")
            for name in _BYPASSED
        )
        and not _observable(layer)
        and layer.activation == "silu"
        and type(layer.conv1d) is torch.nn.Conv1d
        and layer.conv1d.bias is None
        and layer.conv1d.groups
        == layer.conv1d.in_channels
        == layer.conv1d.out_channels
        == 8192
        and layer.conv1d.kernel_size == (4,)
        and layer.conv1d.dilation == layer.conv1d.stride == (1,)
        and not hasattr(layer.conv1d, "_hf_hook")
        and (layer.num_k_heads, layer.num_v_heads, layer.key_dim, layer.value_dim)
        == (16, 32, 2048, 4096)
        and layer.head_v_dim == layer.head_k_dim == 128
        and not hasattr(layer, "_hf_hook")
        and all(
            _projection(projection, packed_linear)
            and (projection.in_features, projection.out_features) == (2048, channels)
            and not hasattr(projection, "_hf_hook")
            for projection, channels in (
                (layer.in_proj_qkv, 8192),
                (layer.in_proj_z, 4096),
                (layer.in_proj_a, 32),
                (layer.in_proj_b, 32),
            )
        )
    )


def decode(original, factors, hidden_states, cache=None, attention_mask=None, **kwargs):
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_mask_to_padding_states,
    )

    layer = original.__self__
    x = hidden_states
    device = x.device
    index = layer.layer_idx
    batch = x.size(0) if x.ndim == 3 else 0
    if (
        layer.training
        or x.shape != (batch, 1, 2048)
        or batch not in BATCHES
        or x.dtype != torch.bfloat16
        or type(cache) is not DynamicCache
        or not supported(x)
        or layer.A_log.is_inference()
        or layer.dt_bias.is_inference()
        or decay.stamp(layer.A_log, layer.dt_bias) != factors[0]
        or _observable(layer)
        or cache.is_recording_past(index)
        or (attention_mask is not None and attention_mask.shape != (batch, 1))
        or any(
            kwargs.get(k) is not None
            for k in ("seq_idx", "cu_seq_lens_q", "cu_seqlens", "cache_params")
        )
    ):
        return original(
            hidden_states, cache=cache, attention_mask=attention_mask, **kwargs
        )

    prev = cache.get_recurrent_state(index)
    history = cache.get_conv_state(index)
    tables = lookup(device)
    if (
        not tensor(prev, device, torch.float32, (batch, 32, 128, 128))
        or not tensor(history, device, x.dtype, (batch, 8192, 4))
        or not tensor(layer.conv1d.weight, device, x.dtype, (8192, 1, 4))
        or history.untyped_storage().data_ptr()
        == layer.conv1d.weight.untyped_storage().data_ptr()
        or not tensor(layer.dt_bias, device, x.dtype, (32,))
        or not tensor(layer.A_log, device, x.dtype, (32,))
        or tables is None
    ):
        return original(
            hidden_states, cache=cache, attention_mask=attention_mask, **kwargs
        )

    x = apply_mask_to_padding_states(x, attention_mask)
    mixed = layer.in_proj_qkv(x)
    z = layer.in_proj_z(x)
    b = layer.in_proj_b(x)
    a = layer.in_proj_a(x)
    if not (
        tensor(a, device, x.dtype, (batch, 1, 32))
        and tensor(b, device, x.dtype, (batch, 1, 32))
        and tensor(mixed, device, x.dtype, (batch, 1, 8192))
        and mixed.untyped_storage().data_ptr() != history.untyped_storage().data_ptr()
    ):
        return original(
            hidden_states, cache=cache, attention_mask=attention_mask, **kwargs
        )
    # From this point the cache is updated exactly once. Retain the
    # original Linear modules and the norm call so their hooks still run.
    cache.increase_count(index, 0)
    filtered = conv._update(
        mixed.transpose(1, 2), history, layer.conv1d.weight.squeeze(1), tables[0]
    )
    q, k, v = [u.view(batch, 1, -1, 128) for u in filtered.split((2048, 2048, 4096), 1)]
    result, state = delta._recurrent(
        q, k, v, a, b, prev, coefficients=(*factors[1], tables[1])
    )
    cache.update_recurrent_state(state, index)
    result = layer.norm(result.view(-1, 128), z.reshape(-1, 128))
    return layer.out_proj(result.reshape(batch, 1, 4096))
