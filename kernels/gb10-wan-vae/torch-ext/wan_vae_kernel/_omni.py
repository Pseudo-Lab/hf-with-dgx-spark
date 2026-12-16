# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Bit-exact nearest-neighbour 2x spatial upsampling for the Wan VAE decoder.

``WanResample`` doubles the height and width of every frame with
``nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact")`` before its
``Conv2d``. With an integer factor of two both ``nearest`` and ``nearest-exact``
map output index ``o`` to input index ``o // 2``, so the operation is a pure
gather: every input element lands in a 2x2 block of the output and no
arithmetic happens. ATen reads channels-first input through a contiguous copy
(the decoder hands it the strided frame-major view ``WanResample`` builds) and
runs its channels-last kernel at about a third of memory bandwidth on GB200; the
kernels here read the input once, in place, and write every output element once.

Channels-first: one program owns ``ROWS`` input rows, loads each as a
contiguous span, interleaves it with itself (``[a, a, b, b, ...]``) and stores
the result to the two identical output rows. Channels-last: one program owns
``BLOCK_W`` pixels x ``BLOCK_C`` channels of one input row and stores each
pixel's channel vector to its four output pixels as contiguous spans.

The wrapper returns ``None`` for anything it does not handle (rank, dtype,
device, layout) so the caller runs ``nn.Upsample.forward``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._utils import _pick_block_width, suggests_channels_last

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# Input elements loaded per program iteration; each is stored four times, so a
# 2048-element load tile keeps 8192 stores in flight per program.
_TILE_ELEMENTS = 2048
_NUM_WARPS = 4
_MAX_BLOCK_C = 1024
_HAS_INTERLEAVE = hasattr(tl, "interleave")


@triton.jit
def _upsample2x_rows_kernel(
    x_ptr,
    out_ptr,
    rows,
    channels,
    height,
    width,
    out_width,
    stride_x_batch,
    stride_x_channel,
    stride_x_height,
    ROWS: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Channels-first: ``ROWS`` input rows -> two identical, width-doubled output rows each.

    Input rows are contiguous spans (``stride(3) == 1``, ``stride(2) == width``)
    but batch and channel strides are arbitrary, so the frame-major view the
    decoder produces is read without a copy. The output is contiguous, so
    flattened input row ``r`` maps to output rows ``2r`` and ``2r + 1``.
    """
    in_rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_mask = in_rows < rows
    in_height = in_rows % height
    rest = in_rows // height
    channel = rest % channels
    batch = rest // channels
    x_row_offsets = batch * stride_x_batch + channel * stride_x_channel + in_height * stride_x_height
    out_row_offsets = (in_rows * 2) * out_width
    for w0 in range(0, width, BLOCK_W):
        cols = w0 + tl.arange(0, BLOCK_W)
        mask = row_mask[:, None] & (cols < width)[None, :]
        values = tl.load(x_ptr + (x_row_offsets[:, None] + cols[None, :]), mask=mask, other=0)
        doubled = tl.interleave(values, values)
        out_cols = 2 * w0 + tl.arange(0, 2 * BLOCK_W)
        out_mask = row_mask[:, None] & (out_cols < out_width)[None, :]
        out_offsets = out_row_offsets[:, None] + out_cols[None, :]
        tl.store(out_ptr + out_offsets, doubled, mask=out_mask)
        tl.store(out_ptr + (out_offsets + out_width), doubled, mask=out_mask)

@triton.jit(
    do_not_specialize=[
        "channels",
        "height",
        "width",
        "width_blocks",
        "stride_x_batch",
        "stride_x_height",
        "stride_x_width",
    ]
)
def _upsample2x_pixels_kernel(
    x_ptr,
    out_ptr,
    channels,
    height,
    width,
    width_blocks,
    stride_x_batch,
    stride_x_height,
    stride_x_width,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Channels-last: ``BLOCK_W`` pixels of one input row -> their 2x2 output pixels.

    Channels are the contiguous dimension, so every pixel's channel vector is
    one contiguous load and four contiguous stores.
    """
    pid = tl.program_id(0).to(tl.int64)
    width_block = pid % width_blocks
    rest = pid // width_blocks
    in_height = rest % height
    batch = rest // height
    cols = width_block * BLOCK_W + tl.arange(0, BLOCK_W)
    x_row = batch * stride_x_batch + in_height * stride_x_height
    out_row_stride = (2 * width).to(tl.int64) * channels
    top = 2 * in_height
    left = 2 * cols
    bottom = top + 1
    right = left + 1
    batch_offset = batch * 2 * height * out_row_stride
    for c0 in range(0, channels, BLOCK_C):
        chans = c0 + tl.arange(0, BLOCK_C)
        mask = (cols < width)[:, None] & (chans < channels)[None, :]
        values = tl.load(x_ptr + (x_row + cols[:, None] * stride_x_width + chans[None, :]), mask=mask, other=0)
        first = batch_offset + top * out_row_stride + left[:, None] * channels + chans[None, :]
        dx = (right - left)[:, None] * channels
        dy = (bottom - top) * out_row_stride
        tl.store(out_ptr + first, values, mask=mask)
        tl.store(out_ptr + first + dx, values, mask=mask)
        tl.store(out_ptr + first + dy, values, mask=mask)
        tl.store(out_ptr + first + dy + dx, values, mask=mask)


def _launch_pixel_upsample(x: torch.Tensor, out: torch.Tensor) -> None:
    batch, channels, height, width = x.shape
    block_c = min(triton.next_power_of_2(channels), _MAX_BLOCK_C)
    block_w = max(1, _TILE_ELEMENTS // block_c)
    width_blocks = triton.cdiv(width, block_w)
    grid = (batch * height * width_blocks,)
    with torch.get_device_module().device(x.device):
        _upsample2x_pixels_kernel[grid](
            x,
            out,
            channels,
            height,
            width,
            width_blocks,
            x.stride(0),
            x.stride(2),
            x.stride(3),
            BLOCK_W=block_w,
            BLOCK_C=block_c,
            num_warps=_NUM_WARPS,
        )


def upsample_nearest_2x(x: torch.Tensor) -> torch.Tensor | None:
    """``F.interpolate(x, scale_factor=(2.0, 2.0), mode="nearest-exact")`` for 4D ``x``, or ``None``.

    Identical to ``mode="nearest"`` as well (both select input index ``o // 2``
    for a factor of two). The output takes the memory format ATen would choose
    (``x.suggest_memory_format()``): contiguous for channels-first input
    (including the strided frame-major view ``WanResample`` produces),
    channels-last for channels-last input. Inputs whose strides are
    channels-last contiguous but that ATen does not treat as channels-last
    decline.
    """
    if not _HAS_INTERLEAVE or x.dim() != 4 or not x.is_cuda or x.dtype not in _SUPPORTED_DTYPES:
        return None
    batch, channels, height, width = x.shape
    if x.numel() == 0:
        return None
    out_shape = (batch, channels, 2 * height, 2 * width)
    channels_last = suggests_channels_last(x)

    if not channels_last and x.stride(3) == 1 and x.stride(2) == width:
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        rows = batch * channels * height
        block_w = _pick_block_width(width)
        rows_per_program = max(1, _TILE_ELEMENTS // block_w)
        grid = (triton.cdiv(rows, rows_per_program),)
        with torch.get_device_module().device(x.device):
            _upsample2x_rows_kernel[grid](
                x,
                out,
                rows,
                channels,
                height,
                width,
                2 * width,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                ROWS=rows_per_program,
                BLOCK_W=block_w,
                num_warps=_NUM_WARPS,
            )
        return out

    if channels_last and channels > 1 and x.is_contiguous(memory_format=torch.channels_last):
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
        _launch_pixel_upsample(x, out)
        return out

    return None


_MAX_INT32 = 2**31 - 1
_BLOCK_SIZE = 512


@triton.jit
def _add_bias_residual_kernel(
    x_ptr,
    bias_x_ptr,
    h_ptr,
    bias_h_ptr,
    out_ptr,
    total,
    channels,
    spatial,
    has_bias_x: tl.constexpr,
    has_bias_h: tl.constexpr,
    channels_inner: tl.constexpr,
    index_64bit: tl.constexpr,
    block_size_const: tl.constexpr,
):
    """``round(round(x + bias_x) + round(h + bias_h))`` for dense ``(N, C, *spatial)`` tensors.

    Reproduces ATen's per-conv ``output.add_(bias)`` (fp32 opmath, one
    rounding) followed by the residual ``x + h`` (fp32 opmath, one rounding)
    without materializing the biased tensors.
    """
    if index_64bit:
        offsets = tl.program_id(0).to(tl.int64) * block_size_const + tl.arange(0, block_size_const).to(tl.int64)
    else:
        offsets = tl.program_id(0) * block_size_const + tl.arange(0, block_size_const)
    mask = offsets < total
    if channels_inner:
        channel = offsets % channels
    else:
        channel = (offsets // spatial) % channels
    dtype = x_ptr.dtype.element_ty

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if has_bias_x:
        bias_x = tl.load(bias_x_ptr + channel, mask=mask, other=0.0).to(tl.float32)
        x = (x + bias_x).to(dtype).to(tl.float32)
    h = tl.load(h_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if has_bias_h:
        bias_h = tl.load(bias_h_ptr + channel, mask=mask, other=0.0).to(tl.float32)
        h = (h + bias_h).to(dtype).to(tl.float32)
    tl.store(out_ptr + offsets, (x + h).to(dtype), mask=mask)


def _bias_ok(bias: torch.Tensor | None, x: torch.Tensor) -> bool:
    if bias is None:
        return True
    return (
        bias.device == x.device
        and bias.dtype in _SUPPORTED_DTYPES
        and bias.dim() == 1
        and bias.numel() == x.shape[1]
        and bias.is_contiguous()
    )


def add_bias_residual(
    x: torch.Tensor,
    bias_x: torch.Tensor | None,
    h: torch.Tensor,
    bias_h: torch.Tensor | None,
) -> torch.Tensor | None:
    """``(x + bias_x) + (h + bias_h)`` with ATen's rounding points, or ``None`` to decline.

    Folds the per-channel convolution bias adds (``output.add_(bias)``) of a
    residual block's ``conv2`` and ``conv_shortcut`` into the residual add.
    ``x`` and ``h`` must share shape, dtype and a dense layout (both contiguous,
    or both channels-last); either bias may be ``None`` when that operand
    already carries its bias.
    """
    if not x.is_cuda or x.dim() not in (4, 5) or x.dtype not in _SUPPORTED_DTYPES:
        return None
    if h.shape != x.shape or h.dtype != x.dtype or h.device != x.device:
        return None
    if x.is_contiguous() and h.is_contiguous():
        channels_inner = False
    else:
        memory_format = torch.channels_last_3d if x.dim() == 5 else torch.channels_last
        channels_last = x.is_contiguous(memory_format=memory_format) and h.is_contiguous(memory_format=memory_format)
        if x.shape[1] < 2 or not channels_last:
            return None
        channels_inner = True
    if not (_bias_ok(bias_x, x) and _bias_ok(bias_h, x)):
        return None
    total = x.numel()
    if total == 0 or total > _MAX_INT32 * 4:
        return None
    channels = x.shape[1]
    spatial = total // (x.shape[0] * channels)

    out = torch.empty_like(x)
    grid = (triton.cdiv(total, _BLOCK_SIZE),)
    with torch.get_device_module().device(x.device):
        _add_bias_residual_kernel[grid](
            x,
            x if bias_x is None else bias_x,
            h,
            x if bias_h is None else bias_h,
            out,
            total,
            channels,
            spatial,
            has_bias_x=bias_x is not None,
            has_bias_h=bias_h is not None,
            channels_inner=channels_inner,
            index_64bit=total >= _MAX_INT32,
            block_size_const=_BLOCK_SIZE,
            enable_fp_fusion=False,
        )
    return out
