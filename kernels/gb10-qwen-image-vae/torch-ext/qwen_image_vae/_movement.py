# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Adapted vLLM-Omni CUDA operations for single-device image inference."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._utils import on_kernel_device, suggests_channels_last

_MAX_INT32 = 2**31 - 1
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_BLOCK_SIZE = 512
_TILE_ELEMENTS = 4096
_NUM_WARPS = 4
_ROWS_BLOCK_W = 256
_ROWS_NUM_WARPS = 8


@triton.jit(do_not_specialize=["height", "out_height", "row_blocks"])
def _pad_rows_kernel(
    x_ptr,
    out_ptr,
    channels,
    height,
    width,
    out_frames,
    out_height,
    out_width,
    pad_height,
    pad_width,
    row_blocks,
    stride_x_batch,
    stride_x_channel,
    stride_x_height,
    stride_x_width,
    ROWS: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_block = pid % row_blocks
    rest = pid // row_blocks
    frame = rest % out_frames
    rest = rest // out_frames
    channel = rest % channels
    batch = rest // channels

    out_rows = row_block * ROWS + tl.arange(0, ROWS)
    row_mask = out_rows < out_height
    in_rows = out_rows - pad_height
    row_valid = row_mask & (in_rows >= 0) & (in_rows < height)
    plane = (batch * channels + channel) * out_frames + frame
    out_row_offsets = (plane * out_height + out_rows) * out_width

    for w0 in range(0, out_width, BLOCK_W):
        cols = w0 + tl.arange(0, BLOCK_W)
        col_mask = cols < out_width
        in_cols = cols - pad_width
        interior = row_valid[:, None] & (col_mask & (in_cols >= 0) & (in_cols < width))[None, :]
        values = tl.zeros([ROWS, BLOCK_W], dtype=x_ptr.dtype.element_ty)
        if frame == out_frames - 1:
            x_plane = x_ptr + batch * stride_x_batch + channel * stride_x_channel
            values = tl.load(
                x_plane + in_rows[:, None] * stride_x_height + in_cols[None, :] * stride_x_width,
                mask=interior,
                other=0,
            )
        store_mask = row_mask[:, None] & col_mask[None, :]
        tl.store(out_ptr + out_row_offsets[:, None] + cols[None, :], values, mask=store_mask)


@triton.jit(do_not_specialize=["height", "out_height"])
def _pad_pixels_kernel(
    x_ptr,
    out_ptr,
    channels,
    height,
    width,
    out_frames,
    out_height,
    out_width,
    pad_height,
    pad_width,
    width_blocks,
    stride_x_batch,
    stride_x_channel,
    stride_x_height,
    stride_x_width,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    width_block = pid % width_blocks
    rest = pid // width_blocks
    out_row = rest % out_height
    rest = rest // out_height
    frame = rest % out_frames
    batch = rest // out_frames
    in_row = out_row - pad_height
    row_valid = (in_row >= 0) & (in_row < height)

    cols = width_block * BLOCK_W + tl.arange(0, BLOCK_W)
    col_mask = cols < out_width
    in_col = cols - pad_width
    interior = col_mask & row_valid & (in_col >= 0) & (in_col < width)
    out_pixels = (((batch * out_frames + frame) * out_height + out_row) * out_width + cols) * channels
    for c0 in range(0, channels, BLOCK_C):
        chans = c0 + tl.arange(0, BLOCK_C)
        chan_mask = chans < channels
        load_mask = interior[:, None] & chan_mask[None, :]
        values = tl.zeros([BLOCK_W, BLOCK_C], dtype=x_ptr.dtype.element_ty)
        if frame == out_frames - 1:
            x_base = x_ptr + batch * stride_x_batch + in_row * stride_x_height
            values = tl.load(
                x_base + in_col[:, None] * stride_x_width + chans[None, :] * stride_x_channel,
                mask=load_mask,
                other=0,
            )
        store_mask = col_mask[:, None] & chan_mask[None, :]
        tl.store(out_ptr + out_pixels[:, None] + chans[None, :], values, mask=store_mask)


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


def _next_power_of_2(value: int) -> int:
    return 1 << max(0, value - 1).bit_length()


def pad_single_frame(x: torch.Tensor, padding: list[int] | tuple[int, ...]) -> torch.Tensor | None:
    if x.ndim != 5 or x.shape[2] != 1 or not on_kernel_device(x) or x.dtype not in _SUPPORTED_DTYPES:
        return None
    if len(padding) != 6 or any(value < 0 for value in padding):
        return None
    left, right, top, bottom, front, back = padding
    if left != right or top != bottom or back != 0 or x.numel() == 0:
        return None

    batch, channels, _, height, width = x.shape
    out_frames = front + 1
    out_height = height + 2 * top
    out_width = width + 2 * left
    channels_last = suggests_channels_last(x)
    out = torch.empty(
        (batch, channels, out_frames, out_height, out_width),
        device=x.device,
        dtype=x.dtype,
        memory_format=torch.channels_last_3d if channels_last else torch.contiguous_format,
    )
    common = (x, out, channels, height, width, out_frames, out_height, out_width, top, left)
    strides = (x.stride(0), x.stride(1), x.stride(3), x.stride(4))
    with torch.get_device_module().device(x.device):
        if channels_last:
            block_c = min(_next_power_of_2(channels), 1024)
            block_w = max(1, _TILE_ELEMENTS // block_c)
            width_blocks = triton.cdiv(out_width, block_w)
            grid = (batch * out_frames * out_height * width_blocks,)
            _pad_pixels_kernel[grid](
                *common, width_blocks, *strides, BLOCK_W=block_w, BLOCK_C=block_c, num_warps=_NUM_WARPS,
            )
        else:
            block_w = min(_next_power_of_2(out_width), _ROWS_BLOCK_W)
            rows_per_program = max(1, _TILE_ELEMENTS // block_w)
            row_blocks = triton.cdiv(out_height, rows_per_program)
            grid = (batch * channels * out_frames * row_blocks,)
            _pad_rows_kernel[grid](
                *common, row_blocks, *strides, ROWS=rows_per_program, BLOCK_W=block_w, num_warps=_ROWS_NUM_WARPS,
            )
    return out


def _plane_layout(x: torch.Tensor) -> tuple[int, int, int] | None:
    """``(channels_outer, plane_size, channel_stride)`` if ``x``'s frames are contiguous planes.

    Channels-first (including the frame-major view ``WanResample`` emits): each
    ``(batch, channel, frame)`` plane is ``H * W`` contiguous elements.
    Channels-last: each ``(batch, frame)`` plane is ``H * W * C`` contiguous elements.
    """
    _, channels, _, height, width = x.shape
    if x.stride(4) == 1 and x.stride(3) == width:
        return channels, height * width, x.stride(1)
    if channels > 1 and x.stride(1) == 1 and x.stride(4) == channels and x.stride(3) == width * channels:
        return 1, height * width * channels, 0
    return None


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
    if not on_kernel_device(x) or x.dim() not in (4, 5) or x.dtype not in _SUPPORTED_DTYPES:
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
        kernel = _add_bias_residual_kernel
        kernel[grid](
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
