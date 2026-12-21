"""Join the BF16 up projection with the four residual channels during prefill."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import cache

import torch
import torch.nn.functional as F

from . import dense, front, prompt_heads, refine

_HEADS = ContextVar("gb10_prompt_heads", default=None)
_PLAN = ContextVar("gb10_prompt_mix", default=None)


def _run(binding, inner, matrix, normalized, inject, tables):
    # Each projection has 8192 rows. Group the corresponding columns
    # of the four channels on a warp without repacking the weights.
    device = inner.device
    n = inner.size(1)
    if (
        not 256 <= n <= 32768
        or device.type != "cuda"
        or device.index != torch.cuda.current_device()
    ):
        raise ValueError("Use one 256..32768 row prompt on the active GB10")
    bf = torch.bfloat16
    refine._tensor(inner, (1, n, 256), bf, device, 16)
    refine._tensor(matrix, (8192, 256), bf, device, 16)
    refine._tensor(normalized, (1, n, 8192), bf, device, 4)
    for t in tables[1:3]:
        refine._tensor(t, (65536,), bf, device, 2)
    y = inner.new_empty((1, n, 2048))
    weights = None
    if inject is not None:
        refine._tensor(inject, (1, n, 4), bf, device, 4)
        weights = torch.empty_like(inject)
    width = 64 if n <= 2048 else 32
    name = f"prompt_mix{width}"
    _, functions, launch = binding
    # For the last mixer the inject pointers are unused. Supply live
    # pointers without allocating dummy [n,4] tensors on every call.
    launch(
        functions[name],
        2048 // width,
        256,
        inner,
        matrix,
        normalized,
        tables[1],
        y,
        inner if inject is None else inject,
        tables[2],
        y if weights is None else weights,
        rows=(n + 63) // 64,
        control=n | (int(inject is not None) << 32),
    )
    return y, weights


@cache
@torch.inference_mode()
def _probe(context, index, attention):
    """Run synthetic inputs once per CUDA context, outside inference timing."""
    binding = (*front._functions(context, index), front._launch)
    device = torch.device("cuda", index)
    tables = attention.tables.lookup(device)
    rng = torch.Generator(device=device).manual_seed(5806)

    def sample(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng)

    w = sample(8192, 256) * 0.035
    for n in (257, 2177):
        x, s, f = sample(1, n, 256), sample(1, n, 8192), sample(1, n, 4)
        s[:, 0].fill_(-0.0)
        s[:, 1].mul_(2.0**-127)
        x[:, 2].fill_(0.0)
        x[:, 3].mul_(2.0**-126)
        ref = attention.gates._combine(s, F.linear(x, w), f, tables)
        result = _run(binding, x, w, s, f, tables)
        if not all(
            torch.equal(a.view(torch.int16), b.view(torch.int16))
            for a, b in zip(ref, result, strict=True)
        ):
            return False
    return True


def _recording(runner, n):
    from . import checks, prompt_routes

    plan = _PLAN.get()
    return (
        256 <= n <= 2048
        and plan is not None
        and plan[0] is runner
        and checks._CAPTURING.get()
        and prompt_routes._ACTIVE.get()
        and prompt_routes._PENDING.get() is not None
    )


def _mix(original, runner, calls, hyper_input):
    x = hyper_input
    op = original.__self__
    up = op.input_mix_weight_up
    if (
        front._ACTIVE.get() is not runner.front
        or front._PENDING.get() is not None
        or x.ndim != 3
        or x.size(0) != 1
        or not 256 <= x.size(1) <= 32768
        or x.device != runner.device
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.is_neg()
        or op.training
        or up.training
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.compiler.is_compiling()
        or (
            (capturing := torch.cuda.is_current_stream_capturing())
            and not _recording(runner, x.size(1))
        )
        or type(up) is not dense.PackedLinear
        or "forward" in vars(up)
        or up._forward_hooks
        or up._forward_pre_hooks
        or up._signature() != up._storage
    ):
        return original(x)
    norm = op.hc_norm(x)
    verdicts = _HEADS.get()
    pair = (
        None
        if verdicts is None
        else prompt_heads.project(runner, op, norm, verdicts, calls)
    )
    if pair is None:
        inner = F.silu(op.input_mix_weight_down(norm) / 4)
        inject = (
            None if op.block_inject_weight is None else op.block_inject_weight(norm)
        )
    else:
        inner, inject = pair
    matrix = getattr(up, "_gb10_prompt_weight", None)
    if matrix is None:
        matrix = dense.unpack(up.packed).view(8192, 256)
    out, weights = _run(runner.front, inner, matrix, norm, inject, runner.tables)
    if capturing:
        front._hit("prompt_mix_graph")
    calls["prompt_mix64" if x.size(1) <= 2048 else "prompt_mix32"] += 1
    if weights is None:
        return out
    return out, x, weights


@contextmanager
def install(runner, *, heads=False, head_tiles=None):
    """Wrap only a qualified decoder's private Qwen4 gated residuals."""
    from cuda.bindings import driver as cu

    if type(heads) is not bool:
        raise TypeError("Pass a bool to enable joint prompt heads")
    if head_tiles is not None and not heads:
        raise ValueError("Prompt head tiles require heads=True")
    choices = prompt_heads.HeadPlan(head_tiles) if head_tiles is not None else {}
    if (
        _PLAN.get() is not None
        or runner.front is None
        or runner.tables is None
        or runner._prefill_graphs
        or runner.busy
        or torch.cuda.is_current_stream_capturing()
        or runner.device.index != torch.cuda.current_device()
    ):
        raise ValueError(
            "Use an idle stream decoder before preparing any prefill graphs"
        )
    mod = runner.attention
    status, ctx = cu.cuCtxGetCurrent()
    if (
        status != cu.CUresult.CUDA_SUCCESS
        or not int(ctx)
        or not _probe(int(ctx), runner.device.index, mod)
    ):
        raise RuntimeError("The prompt mixer failed its bitwise check")
    ops = [
        op
        for layer in runner.text.layers
        for op in (layer.attn_hyper_connection, layer.mlp_hyper_connection)
    ]
    ops.append(runner.text.hyper_connection_mixer)
    if len(ops) != 81 or any(
        getattr(op.forward, "_gb10_target", None) is not mod.gates.residual
        or type(op.input_mix_weight_up) is not dense.PackedLinear
        or op.input_mix_weight_up.out_features != 8192
        or op.input_mix_weight_up.in_features != 256
        for op in ops
    ):
        raise ValueError("Expected 81 qualified Qwen4 gated residuals")
    calls = Counter()
    token = _PLAN.set((runner, tuple(ops), calls))
    probe = _HEADS.set(choices if heads else None)
    try:
        yield calls
    finally:
        _HEADS.reset(probe)
        _PLAN.reset(token)


@contextmanager
def prefill(runner):
    """Install only inside the private prefill after the decoder's guards.

    Decode and its graphs never see replaced methods. Restore every
    original bound method, including on exceptions, without editing the
    captured method table or relaxing its identity check.
    """
    selected = _PLAN.get()
    if selected is None or selected[0] is not runner:
        yield
        return
    _, ops, calls = selected
    with ExitStack() as stack:
        for op in ops:
            stack.enter_context(
                runner.attention.integration._replace(op, _mix, runner, calls)
            )
        yield
