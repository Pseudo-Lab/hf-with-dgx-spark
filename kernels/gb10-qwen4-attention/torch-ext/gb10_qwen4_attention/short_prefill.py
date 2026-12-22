"""Private exact two-stage DeltaNet path for a fresh, qualified GB10 group.

The owner submits a fixed number of distinct requests. It validates each
length before allocating the immutable span table and owns its stream.
This path never takes a previous state or a partially filled group.
"""

import torch

from . import chunk_scan, fused, membership
from .runtime import supported, tensor


def rates(g, beta, span, width):
    rows = span.numel() // 2
    n = g.size(1)
    if (
        type(width) is not int
        or width not in (64, 128)
        or rows not in (4, 8, 16)
        or not rows * (33 if width == 64 else 65) <= n <= rows * width
        or not supported(g)
        or not tensor(g, g.device, torch.float32, (1, n, 32))
        or not tensor(beta, g.device, torch.bfloat16, (1, n, 32))
        or not tensor(span, g.device, torch.int32, (2 * rows,))
    ):
        raise ValueError("Use contiguous independent prompt coefficients on GB10")
    fns = membership._loaded(g.device)
    if fns is None:
        raise ValueError("Missing GB10 CUDA Rust module")
    cum = g.new_empty((rows, 32, width // 64, 64))
    scale = beta.new_empty((rows, width, 32))
    membership._launch(
        fns["prefill_rates"],
        width // 16,
        256,
        g,
        beta,
        span,
        cum,
        scale,
        rows=rows,
        control=n,
    )
    return cum, scale


def dispatch(t, cum, beta):
    rows, width = t.shape[:2]
    if (
        rows not in (4, 8, 16)
        or width not in (64, 128)
        or not supported(t)
        or not tensor(t, t.device, torch.bfloat16, (rows, width, 8192))
        or not tensor(cum, t.device, torch.float32, (rows, 32, width // 64, 64))
        or not tensor(beta, t.device, torch.bfloat16, (rows, width, 32))
        or t.data_ptr() % 8
    ):
        raise ValueError(
            "Use 4, 8 or 16 independent short DeltaNet prompts with aligned QKV"
        )
    fns = membership._loaded(t.device)
    if fns is None:
        raise ValueError("Missing GB10 CUDA Rust module")
    q, k, v = (
        raw.unflatten(-1, (-1, 128)) for raw in t.split((2048, 2048, 4096), dim=-1)
    )
    planes = fused._compute(fns["fused_delta_prepare"], q, k, v, beta, cum)
    state = cum.new_zeros((rows, 32, 128, 128))
    return chunk_scan._run(fns["delta_scan"], *planes, cum[..., -1].exp(), state, width)


def _rows(span, device, count):
    rows = span.numel() // 3
    if (
        type(count) is not int
        or rows not in (4, 8, 16)
        or not rows <= count <= 2 * rows
        or not tensor(span, device, torch.int32, (3 * rows,))
    ):
        raise ValueError("Use one private span triple per independent prompt")
    return rows


def rates_rows(g, beta, span, count):
    """One or two chunks per request. Cumulative storage is chunk-major."""
    rows = _rows(span, g.device, count)
    n = g.size(1)
    if (
        not 33 * rows + 32 * (count - rows) <= n <= 64 * count
        or not supported(g)
        or not tensor(g, g.device, torch.float32, (1, n, 32))
        or not tensor(beta, g.device, torch.bfloat16, (1, n, 32))
    ):
        raise ValueError("Use contiguous independent prompt coefficients on GB10")
    fns = membership._loaded(g.device)
    if fns is None:
        raise ValueError("Missing GB10 CUDA Rust module")
    cum = g.new_empty((count, 32, 1, 64))
    scale = beta.new_empty((count, 64, 32))
    membership._launch(
        fns["prefill_rates_rows"],
        8,
        256,
        g,
        beta,
        span,
        cum,
        scale,
        rows=rows,
        control=(count << 32) | n,
    )
    return cum, scale


def dispatch_rows(t, cum, beta, span, *, skip_zero=False, tokens=None):
    """Prepare all real chunks in parallel and scan just this row's chunks."""
    if type(skip_zero) is not bool:
        raise ValueError("Expected a boolean zero-state flag")
    count = t.size(0)
    rows = _rows(span, t.device, count)
    if tokens is not None and (
        not skip_zero
        or type(tokens) is not int
        or not 33 * rows + 32 * (count - rows) <= tokens <= 64 * count
    ):
        raise ValueError(
            "Use the exact token count of fresh packed rows with skip_zero=True"
        )
    if (
        not supported(t)
        or not tensor(t, t.device, torch.bfloat16, (count, 64, 8192))
        or not tensor(cum, t.device, torch.float32, (count, 32, 1, 64))
        or not tensor(beta, t.device, torch.bfloat16, (count, 64, 32))
        or t.data_ptr() % 8
    ):
        raise ValueError("Use aligned chunk-major QKV, cumulative decays and scales")
    fns = membership._loaded(t.device)
    if fns is None:
        raise ValueError("Missing GB10 CUDA Rust module")
    q, k, v = (
        raw.unflatten(-1, (-1, 128)) for raw in t.split((2048, 2048, 4096), dim=-1)
    )
    planes = fused._compute(fns["fused_delta_prepare"], q, k, v, beta, cum)
    final = cum.new_empty((rows, 32, 128, 128))
    if tokens is None:
        kernel = "delta_scan_start" if skip_zero else "delta_scan_rows"
        out = t.new_empty((count, 64, 32, 128))
        control = count
    else:
        kernel = "delta_scan_flat"
        out = t.new_empty((1, tokens, 32, 128))
        control = (tokens << 32) | count
    membership._launch(
        fns[kernel],
        128,
        128,
        *planes,
        cum[..., -1].exp(),
        span,
        final,
        out,
        rows=rows,
        control=control,
    )
    return out, final
