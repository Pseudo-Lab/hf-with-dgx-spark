"""Optional CUDA graph replay for fixed-shape, stateless decode modules."""

from threading import get_ident

import torch

from . import experts
from .checks import qualified
from .runtime import supported, tensor


def _hooks(modules):
    scope = torch.nn.modules.module
    return (
        scope._global_forward_hooks
        or scope._global_forward_pre_hooks
        or any(m._forward_hooks or m._forward_pre_hooks for m in modules)
    )


def _same(u, v):
    return torch.equal(u.view(torch.int16), v.view(torch.int16))


def capture(layer, width, stream):
    """Warm and capture one module. Never include a cache or a user's prompt."""
    device = next(layer.parameters()).device
    owner = get_ident()
    caller = torch.cuda.current_stream(device)
    modules = tuple(layer.modules())
    parameters = [
        (m._parameters, name, p, p.data_ptr())
        for m in modules
        for name, p in m.named_parameters(recurse=False)
    ]
    children = [
        (m._modules, name, c) for m in modules for name, c in m.named_children()
    ]
    residual = width == 8192
    argument = "hyper_input" if residual else "hidden_states"
    impl = None if residual else layer.experts.config._experts_implementation
    x = ((torch.arange(width, device=device) % 127 - 63).float() / 1024).bfloat16()[
        None, None, :
    ]
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        for _ in range(3):
            eager = layer(x)
    caller.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = layer(x)
    graph.replay()
    if residual:
        valid = _same(eager[0], out[0]) and _same(eager[2], out[2])
    else:
        valid = _same(eager, out)
    if not valid:
        return None

    def replay(original, *args, **kwargs):
        if len(args) == 1 and not kwargs:
            hidden = args[0]
        elif not args and len(kwargs) == 1 and argument in kwargs:
            hidden = kwargs[argument]
        else:
            return original(*args, **kwargs)
        if (
            get_ident() != owner
            or layer.training
            or not torch.is_inference_mode_enabled()
            or not tensor(hidden, device, torch.bfloat16, x.shape)
            or not supported(hidden)
            or torch.cuda.current_stream(device) != caller
            or torch.cuda.is_current_stream_capturing()
            or _hooks(modules[1:])
            or any(
                d.get(k) is not p or p.data_ptr() != ptr for d, k, p, ptr in parameters
            )
            or any(d.get(k) is not v for d, k, v in children)
            or (
                not residual
                and (
                    not experts._backend()
                    or layer.experts.config._experts_implementation != impl
                )
            )
        ):
            return original(*args, **kwargs)
        x.copy_(hidden)
        graph.replay()
        # Callers may retain and mutate results across independent sequences.
        if residual:
            return out[0].clone(), hidden, out[2].clone()
        return out.clone()

    return replay


def install(model, replace, stack):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

    if not torch.is_inference_mode_enabled():
        raise RuntimeError("Capture requires torch.inference_mode()")
    stream = None
    for layer in model.modules():
        if (
            type(layer) is m.Qwen4MoeTextGatedResidual
            and layer.block_inject_weight is not None
        ):
            if (layer.hc_count, layer.hidden_size) != (4, 2048):
                continue
            width = 8192
        elif type(layer) is m.Qwen4MoeTextSparseMoeBlock and experts._backend():
            if (
                type(layer.experts) is not m.Qwen4MoeTextExperts
                or (layer.gate.hidden_dim, layer.gate.top_k, layer.gate.num_experts)
                != (2048, 8, 256)
                or layer.experts.config._experts_implementation
                not in ("auto", "batched_mm")
                or layer.experts._is_expert_parallel
            ):
                continue
            width = 2048
        else:
            continue
        param = next(layer.parameters())
        if (
            layer.training
            or not supported(param)
            or torch.cuda.is_current_stream_capturing()
            or any(
                p.dtype != torch.bfloat16 or p.device != param.device
                for p in layer.parameters()
            )
            or _hooks(layer.modules())
            or (width == 2048 and not qualified("experts", param.device))
        ):
            continue
        if stream is None:
            stream = torch.cuda.Stream(device=param.device)
        replay = capture(layer, width, stream)
        if replay is not None:
            stack.enter_context(replace(layer, replay))
