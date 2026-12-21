"""Lossless Qwen4 prefill on the original, unpaired expert planes.

Only the private, serial prompt path opts in. The six job counts, sorted
indices and all input buffers are produced or validated in this process.
No dense experts or reference outputs are constructed on the warm path.
"""

from contextlib import contextmanager
from functools import cache

import torch

from . import exponent, front, kernels, refine


def _inverse(binding, index):
    _, functions, launch = binding
    slots = index.numel()
    inv = index.new_empty((slots,), dtype=torch.int32)
    launch(
        functions["w3_inverse"], (slots + 127) // 128, 128, index, inv, control=slots
    )
    front._hit("w3_inverse")
    return inv


def _project(binding, x, w, index, plan, silu):
    """Unsorted token rows in, sorted gated rows out. Down stays sorted."""
    _, functions, launch = binding
    offsets, jobs, sizes, mid, long = plan
    down = w.suffix == "down"
    slots = index.numel()
    width = kernels._long_name(long, down)
    if (sizes[6], mid) != (slots, 32):
        raise ValueError("Invalid expert tile geometry")
    y = x.new_empty((slots, 2048 if down else 512))
    for j, kind in ((0, "one"), (1, "short"), (2 + down, "mid"), (4 + down, "long")):
        if not sizes[j]:
            continue
        args = (x, w.low, w.high, w.literals, offsets, jobs[j], y)
        if j == 0 and down:
            name = "exp_one_down"
            launch(functions[name], 16, 256, *args, rows=sizes[j])
        else:
            name = (
                f"exp_{width}_{w.suffix}"
                if kind == "long" and width != "long"
                else f"exp_fused_{kind}_{w.suffix}"
            )
            launch(
                functions[name],
                (16 if down else 8) if j else 32,
                256 if j else 64,
                *args,
                index,
                silu,
                rows=sizes[j],
            )
        front._hit(name)
    return y


@cache
@torch.inference_mode()
def _check(context, device):
    """Qualify once per CUDA context, independently of any model or prompts."""
    binding = exponent.qualify(device)
    if binding[1] is not front._functions(context, device.index)[1]:
        raise RuntimeError("Mismatched CUDA context")
    counts = (1, 2, 15, 16, 17, 20, 21, 22, 31, 32, 33, 64, 65, 79, 80, 81, 129)
    counts += (8 - sum(counts) % 8,)
    gen = torch.Generator(device=device).manual_seed(167)
    active = torch.repeat_interleave(
        torch.arange(len(counts), device=device), torch.tensor(counts, device=device)
    )
    slots = len(active)
    routes = active[torch.randperm(slots, device=device, generator=gen)].view(-1, 8)
    index, plan = kernels.schedule(routes, checked=True)
    silu = torch.nn.functional.silu(
        torch.arange(65536, device=device).short().view(torch.bfloat16)
    )

    def values(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=gen)

    def equal(a, b):
        if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
            raise RuntimeError("Inexact BF16 expert prefill")

    x = values(slots // 8, 2048)
    expanded, inverse = front._fanout(binding, x, index)
    equal(_inverse(binding, index), inverse)
    for m, k in ((1024, 2048), (2048, 512)):
        raw = values(len(counts), m, k) * 0.03125
        raw[::2, 0].zero_()
        w = exponent.Exponents(raw, binding)
        expected = torch.nn.functional.grouped_mm(
            expanded, raw.transpose(1, 2), offs=plan[0][: len(counts)]
        )
        if k == 2048:
            a, b = expected.chunk(2, -1)
            expected = torch.nn.functional.silu(a) * b
        x = _project(binding, x, w, index, plan, silu)
        equal(x, expected)
        expanded = expected


def _weights(w, shape, device):
    if (
        type(w) is not exponent.Exponents
        or w._family != "exp"
        or w.shape != shape
        or w.suffix != ("up" if shape[2] == 2048 else "down")
    ):
        raise ValueError("Expected original unpaired BF16 experts")
    size = shape[0] * shape[1] * shape[2] // 64
    refine._tensor(w.low, (size, 16), torch.int32, device, 16)
    refine._tensor(w.high, (size, 7), torch.int32, device, 8)
    refine._tensor(w.literals, (w.literals.size(0), 16), torch.int32, device, 16)


@contextmanager
def enabled(silu):
    """Select the decoder's immutable BF16 SiLU table before any capture."""
    from cuda.bindings import driver as cu

    device = torch.device("cuda", torch.cuda.current_device())
    refine._tensor(silu, (65536,), torch.bfloat16, device, 2)
    status, context = cu.cuCtxGetCurrent()
    if (
        status != cu.CUresult.CUDA_SUCCESS
        or not int(context)
        or torch.cuda.is_current_stream_capturing()
    ):
        raise RuntimeError("Initialize staged BF16 prefill outside CUDA graphs")
    _check(int(context), device)
    token = front._EXP_GATE.set(silu)
    try:
        yield
    finally:
        front._EXP_GATE.reset(token)


def routed(binding, x, ids, weights, up, down, act, silu):
    from transformers.activations import SiLUActivation

    from . import prompt_routes

    n = len(x)
    device = x.device
    if (
        not 13 <= n <= 32768
        or device.index != torch.cuda.current_device()
        or torch.is_grad_enabled()
        or (
            torch.cuda.is_current_stream_capturing()
            and prompt_routes._PENDING.get() is None
        )
        or front._ROW_CACHE.get() is not None
        or front._PROMPTS.get()
        or front._PENDING.get() is not None
        or front._DEVICE_PLAN.get()
        or not front._GROUP_NATIVE.get()
        or front._STAGED.get() is not None
    ):
        raise ValueError("Staged BF16 requires a fresh single-stream prompt")
    if not (
        type(act) in (SiLUActivation, torch.nn.SiLU)
        and not getattr(act, "inplace", False)
        and not act._forward_hooks
        and not act._forward_pre_hooks
        and "forward" not in vars(act)
    ):
        raise ValueError("Staged BF16 requires the original pointwise SiLU")
    _weights(up, (256, 1024, 2048), device)
    _weights(down, (256, 2048, 512), device)
    refine._tensor(x, (n, 2048), torch.bfloat16, device, 16)
    refine._tensor(ids, (n, 8), torch.int64, device, 8)
    refine._tensor(weights, (n, 8), torch.bfloat16, device, 2)
    refine._tensor(silu, (65536,), torch.bfloat16, device, 2)
    if prompt_routes._PENDING.get() is not None:
        index, inverse, plan = prompt_routes.staged(binding, ids)
    else:
        tiles = front._projection_plan(n)
        index, plan = (
            kernels._extended_schedule(ids, tiles=tiles)
            if n > 8192 or tiles is not None
            else kernels.schedule(ids, checked=True)
        )
        if plan[2][7] > n:
            raise ValueError("Invalid expert multiplicity")
        inverse = _inverse(binding, index)
    activated = _project(binding, x, up, index, plan, silu)
    out = _project(binding, activated, down, index, plan, silu)
    front._hit("exp_staged")
    front._hit("routed")
    return front._reduce(binding, out, weights, inverse)
