"""One-token graph replay for Qwen4's fixed-shape recurrent decoder blocks."""

from contextlib import ExitStack, contextmanager
from threading import get_ident

import torch

from .checks import _CAPTURING, supported
from .dense import PackedLinear
from .model import _tensor


def _hooks(modules):
    scope = torch.nn.modules.module
    return (
        scope._global_forward_hooks
        or scope._global_forward_pre_hooks
        or any(
            m._forward_hooks or m._forward_pre_hooks or hasattr(m, "_hf_hook")
            for m in modules
        )
    )


def _same(a, b):
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def capture(layer, index, private, stream):
    from transformers.cache_utils import DynamicCache, LinearAttentionLayer

    modules = tuple(layer.modules())
    if _hooks(modules) or any(m.training for m in modules):
        raise ValueError("Capture requires uninstrumented evaluation layers")
    children = [(m._modules, k, c) for m in modules for k, c in m.named_children()]
    tensors = [
        (d, k, t, t.data_ptr())
        for m in modules
        for d in (m._parameters, m._buffers)
        for k, t in d.items()
        if t is not None
    ]
    original = layer.forward
    device = layer.linear_attn.A_log.device
    decay = (layer.linear_attn.A_log, layer.linear_attn.dt_bias)
    versions = tuple(v._version for v in decay)
    owner = get_ident()
    caller = torch.cuda.current_stream(device)
    x = (
        ((torch.arange(8192, device=device) % 257 - 128) / 256)
        .bfloat16()
        .view(1, 1, -1)
    )
    conv = torch.zeros((1, 8192, 4), device=device, dtype=x.dtype)
    state = torch.zeros((1, 32, 128, 128), device=device)
    private.update_conv_state(conv, index, conv_kernel_size=4)
    private.update_recurrent_state(state, index)
    history = private.get_conv_state(index)
    recurrent = private.get_recurrent_state(index)
    options = {"position_embeddings": (None, None), "cache": private}
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        for _ in range(2):
            original(x, **options)
        history.zero_()
        recurrent.zero_()
        expected = original(x, **options)
        conv.copy_(history)
        state.copy_(recurrent)
    caller.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    token = _CAPTURING.set(True)
    try:
        with torch.cuda.graph(graph, stream=stream):
            result = original(x, **options)
    finally:
        _CAPTURING.reset(token)
    history.zero_()
    recurrent.zero_()
    graph.replay()
    if not (
        _same(result, expected) and _same(history, conv) and _same(recurrent, state)
    ):
        raise RuntimeError("Recurrent block replay failed its exact output/state check")

    def replay(original, *args, **kwargs):
        cache = kwargs.get("cache")
        if (
            len(args) != 1
            or not _tensor(args[0], torch.bfloat16, x.shape, device)
            or kwargs.get("conv_mask") is not None
            or kwargs.keys()
            - {
                "position_embeddings",
                "attention_mask",
                "cache",
                "conv_mask",
                "ple_input_ids",
            }
            or type(cache) is not DynamicCache
            or index >= len(cache.layers)
            or type(cache.layers[index]) is not LinearAttentionLayer
            or cache.is_recording_past(index)
            or cache.offloading
            or get_ident() != owner
            or layer.training
            or not torch.is_inference_mode_enabled()
            or not supported(device)
            or torch.cuda.current_stream(device) != caller
            or _hooks(modules[1:])
            or any(v._version != stamp for v, stamp in zip(decay, versions))
            or any(d.get(k) is not c for d, k, c in children)
            or any(
                d.get(k) is not t or t.data_ptr() != addr for d, k, t, addr in tensors
            )
            or layer.mlp.experts.config._experts_implementation != "auto"
        ):
            return original(*args, **kwargs)
        prev = cache.get_recurrent_state(index)
        recent = cache.get_conv_state(index)
        if not (
            _tensor(prev, state.dtype, state.shape, device)
            and _tensor(recent, conv.dtype, conv.shape, device)
        ):
            return original(*args, **kwargs)
        x.copy_(args[0])
        history.copy_(recent)
        recurrent.copy_(prev)
        graph.replay()
        recent.copy_(history)
        cache.update_recurrent_state(recurrent, index)
        cache.increase_count(index, 0)
        return result.clone()

    return replay


@contextmanager
def optimize(model, attention, *, graphs=True):
    """Use the sibling KREW attention package and optional B1 recurrent replay."""
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
    )

    if not torch.is_inference_mode_enabled() or model.training:
        raise RuntimeError("Use torch.inference_mode() and eval()")
    with attention.optimize(model, packed_linear=PackedLinear), ExitStack() as stack:
        if graphs:
            device = model.model.language_model.embed_tokens.weight.device
            if not supported(device):
                raise RuntimeError("Expected the pinned GB10 backend")
            stream = torch.cuda.Stream(device=device)
            private = DynamicCache(config=model.config)
            for index, layer in enumerate(model.model.language_model.layers):
                if (
                    type(layer) is Qwen4MoeTextDecoderLayer
                    and layer.ple is None
                    and layer.layer_type == "linear_attention"
                    and "forward" not in vars(layer)
                    and "forward" in vars(layer.linear_attn)
                ):
                    replay = capture(layer, index, private, stream)
                    stack.enter_context(attention.integration._replace(layer, replay))
        yield model
