"""Keep the BF16 rounding boundary between residual injection and group RMSNorm.

Only the stream decoder installs these adapters on its private, hook-free model.
No weights or activations are cached across prompts. The next norm consumes a
result once, and only for the exact tensor that was passed between the layers.
"""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache

import torch

_CALLS = ContextVar("gb10_residual_calls", default=None)
_READY = ContextVar("gb10_prepared_norm", default=None)


@contextmanager
def fused_residual(enabled=True):
    """Opt into fused prefill before opening the streaming decoder.

    The counter tracks host launches and uses of the matching normalization.
    Graph replay always keeps the choice made during capture.
    """
    if type(enabled) is not bool:
        raise TypeError("Pass a boolean to fused_residual")
    calls = Counter()
    token = _CALLS.set(calls if enabled else None)
    try:
        yield calls
    finally:
        _CALLS.reset(token)


def _valid(tensor, device, shape):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype == torch.bfloat16
        and tensor.shape == shape
        and tensor.is_contiguous()
        and not tensor.is_neg()
        and tensor.data_ptr() % 8 == 0
    )


def _eligible(layer, x, y, f):
    if (
        not x.is_cuda
        or x.ndim != 3
        or not 256 <= x.size(1) <= 32768
        or x.device.index != torch.cuda.current_device()
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.compiler.is_compiling()
    ):
        return False
    n = x.size(1)
    return (
        not layer.training
        and layer.eps == 1e-6
        and layer.group_size == 2048
        and _valid(x, x.device, (1, n, 8192))
        and _valid(y, x.device, (1, n, 2048))
        and _valid(f, x.device, (1, n, 4))
        and _valid(layer.weight, x.device, (8192,))
    )


def _run(binding, x, y, f, weight):
    _, functions, launch = binding
    out, norm = torch.empty_like(x), torch.empty_like(x)
    launch(functions["residual_norm"], x.size(1), 128, x, y, f, weight, out, norm)
    return out, norm


@cache
@torch.inference_mode()
def _probe(context, index):
    from . import front

    binding = (*front._functions(context, index), front._launch)
    device = torch.device("cuda", index)
    generator = torch.Generator(device=device).manual_seed(5392)

    def sample(*shape):
        return torch.randn(
            shape, device=device, dtype=torch.bfloat16, generator=generator
        )

    n = 257
    x, y, f = sample(1, n, 8192), sample(1, n, 2048), sample(1, n, 4)
    weight = sample(8192)
    x[:, 0].fill_(-0.0)
    y[:, 0].fill_(-0.0)
    x[:, 1].mul_(2.0**-126)
    y[:, 1].mul_(2.0**-129)
    f[:, 2].fill_(-1)
    x[:, 2].view(1, 4, 2048).copy_(y[:, 2:3])
    weight[::31].fill_(-1)
    joined, norm = _run(binding, x, y, f, weight)
    expected = x + (y.unsqueeze(-2) * f.unsqueeze(-1)).flatten(-2)
    grouped = expected.float().view(1, n, 4, 2048)
    scaled = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + 1e-6)
    wanted = (scaled.flatten(-2) * (weight.float() + 1)).bfloat16()
    return torch.equal(
        joined.view(torch.int16), expected.view(torch.int16)
    ) and torch.equal(norm.view(torch.int16), wanted.view(torch.int16))


def prepare(binding, layer, x, y, f):
    calls = _CALLS.get()
    if (
        layer is None
        or calls is None
        or binding is None
        or not _eligible(layer, x, y, f)
    ):
        return None
    out, norm = _run(binding, x, y, f, layer.weight)
    _READY.set((layer, out, layer.weight, norm, calls))
    calls["residual_norm"] += 1
    return out


def _consume(original, layer, x):
    item = _READY.get()
    if item is not None:
        _READY.set(None)
        owner, joined, weight, norm, calls = item
        if (
            owner is layer
            and x is joined
            and layer.weight is weight
            and _CALLS.get() is calls
        ):
            calls["consumed"] += 1
            return norm
    return original(x)


def install(text, attention, stack):
    if _CALLS.get() is None or torch.cuda.is_current_stream_capturing():
        return {}
    from cuda.bindings import driver as cu

    status, context = cu.cuCtxGetCurrent()
    index = text.embed_tokens.weight.device.index
    if (
        status != cu.CUresult.CUDA_SUCCESS
        or not int(context)
        or not _probe(int(context), index)
    ):
        return {}
    # The PLE update between layers 0 and 1 changes the residual.
    layers = text.layers
    plans = {}
    for i, layer in enumerate(layers):
        following = None
        if i + 1 == len(layers):
            following = text.hyper_connection_mixer.hc_norm
        elif layers[i + 1].ple is None:
            following = layers[i + 1].attn_hyper_connection.hc_norm
        stages = (layer.mlp_hyper_connection.hc_norm, following)
        for norm in stages:
            if norm is None:
                continue
            if (
                getattr(norm.forward, "_gb10_target", None)
                is not attention.integration.norm.rms
            ):
                return {}
        plans[layer] = stages
    for pair in plans.values():
        for norm in pair:
            if norm is not None:
                stack.enter_context(
                    attention.integration._replace(norm, _consume, norm)
                )
    return plans
