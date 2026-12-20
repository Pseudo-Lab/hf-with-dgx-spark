"""Short, independent Gated DeltaNet requests sharing a common chunk count."""

import os

import torch
import triton
import triton.language as tl

from . import checks


def width_for(sizes, *, quartet=False):
    """Stack complete groups only. An extra all-zero chunk can change the state."""
    # A tail of four in a larger FIFO group keeps its original schedule.
    # Only a cohort with qualified four-request waves may opt in.
    if type(quartet) is not bool:
        raise ValueError("Expected a boolean quartet flag")
    if len(sizes) not in ((4, 8, 16) if quartet else (8, 16)) or not all(
        type(v) is int for v in sizes
    ):
        return None
    if 33 <= min(sizes) and max(sizes) <= 64:
        return 64
    if 65 <= min(sizes) and max(sizes) <= 128:
        return 128
    return None


@triton.jit(do_not_specialize=["width", "tokens"])
def _conv(X, W, Table, Span, Output, width, tokens):
    # One axis per request. Input and output have no shared history.
    row = tl.program_id(1)
    start = tl.load(Span + 2 * row)
    length = tl.load(Span + 2 * row + 1)
    valid_span = (
        (start >= 0) & (length > 0) & (length <= width) & (start <= tokens - length)
    )
    length = tl.where(valid_span, length, 0)
    pid = tl.program_id(0)
    t = pid // 32
    col = pid % 32 * 256 + tl.arange(0, 256)
    valid = t < length
    acc = tl.full((256,), 0.0, tl.float32)
    for j in tl.static_range(4):
        src = t - 3 + j
        x = tl.load(
            X + (start + src) * 8192 + col, mask=valid & (src >= 0), other=0.0
        ).to(tl.float32)
        w = tl.load(W + col * 4 + j).to(tl.float32)
        acc = tl.where(src >= 0, tl.fma(x, w, acc), acc)
    index = acc.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
    act = tl.load(Table + index)
    tl.store(Output + (row * width + t) * 8192 + col, tl.where(valid, act, 0.0))


def plan(sizes, device, *, quartet=False):
    """Copy one span table per group of fresh prompts, shared by all 30 layers."""
    width = width_for(sizes, quartet=quartet)
    if width is None:
        return None
    if (
        not checks.supported(device)
        or torch.cuda.is_current_stream_capturing()
        or torch.get_float32_matmul_precision() != "highest"
        or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
    ):
        raise ValueError("Use the qualified GB10 FP32 backend outside graph capture")
    start = 0
    data = []
    for n in sizes:
        data.extend((start, n))
        start += n
    host = torch.tensor(data, device="cpu", dtype=torch.int32, pin_memory=True)
    return host.to(device, non_blocking=True), width


def _prepare(x, w, table, g, beta, span, width):
    # Span is private and must be created by plan for these same prompt sizes.
    n = x.size(1)
    rows = span.numel() // 2
    if (
        rows not in (4, 8, 16)
        or width not in (64, 128)
        or any(
            data.device != x.device
            or data.dtype != dtype
            or data.shape != shape
            or not data.is_contiguous()
            or data.is_neg()
            for data, dtype, shape in (
                (x, torch.bfloat16, (1, n, 8192)),
                (w, torch.bfloat16, (8192, 4)),
                (table, torch.bfloat16, (65536,)),
                (g, torch.float32, (1, n, 32)),
                (beta, torch.bfloat16, (1, n, 32)),
                (span, torch.int32, (2 * rows,)),
            )
        )
    ):
        raise ValueError("Use contiguous QKV, weights, SiLU and coefficient buffers")
    y = x.new_empty((rows, width, 8192))
    _conv[(width * 32, rows)](
        x, w, table, span, y, width, n, num_warps=4, enable_fp_fusion=False
    )
    return y


def run(short, op, x, reqs, sizes, table, g, beta, layout):
    # Keep cache ownership and cumulative positions with Transformers.
    # Only the causal convolution and following math share CUDA launches.
    i = op.layer_idx
    for r, item in zip(reqs, x.split(sizes, dim=1), strict=True):
        if (
            r.cache.get_recurrent_states_to_keep(i)
            or r.cache.get_recurrent_state(i, state_idx=0) is not None
            or r.cache.get_conv_state(i, state_idx=0) is not None
        ):
            raise ValueError("Use fresh recurrent and convolution state")
        r.cache.update_conv_state(
            item.transpose(1, 2), i, state_idx=0, conv_kernel_size=4
        )
    t = _prepare(x, op.conv1d.weight.squeeze(1), table, g, beta, *layout)
    cumulative, scale = short.rates(g, beta, *layout)
    output, state = short.dispatch(t, cumulative, scale)
    for r, s in zip(reqs, state.split(1), strict=True):
        r.cache.update_recurrent_state(s, i)
    return torch.cat([output[j : j + 1, :n] for j, n in enumerate(sizes)], dim=1)
