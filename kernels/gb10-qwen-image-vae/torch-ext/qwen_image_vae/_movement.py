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
_TRANSPOSE_BLOCK = 64

@triton.jit(do_not_specialize=["height", "out_height", "row_blocks"])
def _cat_pad_rows_kernel(
    x_ptr,
    cache_ptr,
    out_ptr,
    keep_ptr,
    channels,
    frames,
    height,
    width,
    cache_frames,
    out_frames,
    out_height,
    out_width,
    zero_front_frames,
    pad_height,
    pad_width,
    keep_start,
    keep_frames,
    row_blocks,
    stride_x_batch,
    stride_x_channel,
    stride_x_frame,
    stride_x_height,
    stride_x_width,
    stride_cache_batch,
    stride_cache_channel,
    stride_cache_frame,
    stride_cache_height,
    stride_cache_width,
    has_cache: tl.constexpr,
    has_keep: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Channels-first output: one program fills ``ROWS`` consecutive rows of one ``(batch, channel, frame)`` plane.

    All rows of a program share one source (x, cache or causal zero padding),
    selected once with scalar control flow, so each ``[ROWS, BLOCK_W]`` tile is a
    single masked load and a single store; zero frames are stored without
    loading. Row and column coordinates come from the program id and
    ``tl.arange``; there is no per-element division.
    """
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
    source_frame = frame - zero_front_frames
    plane = (batch * channels + channel) * out_frames + frame
    out_row_offsets = (plane * out_height + out_rows) * out_width
    if has_keep:
        keep_plane = (batch * channels + channel) * keep_frames + (frame - keep_start)
        keep_row_offsets = (keep_plane * height + in_rows) * width

    for w0 in range(0, out_width, BLOCK_W):
        cols = w0 + tl.arange(0, BLOCK_W)
        col_mask = cols < out_width
        in_cols = cols - pad_width
        interior = row_valid[:, None] & (col_mask & (in_cols >= 0) & (in_cols < width))[None, :]
        values = tl.zeros([ROWS, BLOCK_W], dtype=x_ptr.dtype.element_ty)
        if source_frame >= cache_frames:
            x_plane = (
                x_ptr
                + batch * stride_x_batch
                + channel * stride_x_channel
                + (source_frame - cache_frames) * stride_x_frame
            )
            values = tl.load(
                x_plane + in_rows[:, None] * stride_x_height + in_cols[None, :] * stride_x_width,
                mask=interior,
                other=0,
            )
        else:
            if has_cache:
                if source_frame >= 0:
                    cache_plane = (
                        cache_ptr
                        + batch * stride_cache_batch
                        + channel * stride_cache_channel
                        + source_frame * stride_cache_frame
                    )
                    cache_tile = cache_plane + in_rows[:, None] * stride_cache_height
                    values = tl.load(cache_tile + in_cols[None, :] * stride_cache_width, mask=interior, other=0)
        store_mask = row_mask[:, None] & col_mask[None, :]
        tl.store(out_ptr + out_row_offsets[:, None] + cols[None, :], values, mask=store_mask)
        if has_keep:
            if frame >= keep_start:
                tl.store(keep_ptr + keep_row_offsets[:, None] + in_cols[None, :], values, mask=interior)


@triton.jit(do_not_specialize=["height", "out_height"])
def _cat_pad_pixels_kernel(
    x_ptr,
    cache_ptr,
    out_ptr,
    keep_ptr,
    channels,
    frames,
    height,
    width,
    cache_frames,
    out_frames,
    out_height,
    out_width,
    zero_front_frames,
    pad_height,
    pad_width,
    keep_start,
    keep_frames,
    width_blocks,
    stride_x_batch,
    stride_x_channel,
    stride_x_frame,
    stride_x_height,
    stride_x_width,
    stride_cache_batch,
    stride_cache_channel,
    stride_cache_frame,
    stride_cache_height,
    stride_cache_width,
    stride_keep_batch,
    stride_keep_channel,
    stride_keep_frame,
    stride_keep_height,
    stride_keep_width,
    has_cache: tl.constexpr,
    has_keep: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Channels-last output: one program assembles ``BLOCK_W`` pixels x ``BLOCK_C`` channels of one output row.

    The output is written as contiguous channel spans per pixel. The input and
    the cache refresh go through explicit strides, so a channels-first ``x`` can
    be assembled straight into a channels-last output (the tile is loaded
    pixel-contiguous and stored channel-contiguous, a fused transpose) while the
    cache keeps ``x``'s layout.
    """
    pid = tl.program_id(0).to(tl.int64)
    width_block = pid % width_blocks
    rest = pid // width_blocks
    out_row = rest % out_height
    rest = rest // out_height
    frame = rest % out_frames
    batch = rest // out_frames
    in_row = out_row - pad_height
    row_valid = (in_row >= 0) & (in_row < height)
    source_frame = frame - zero_front_frames

    cols = width_block * BLOCK_W + tl.arange(0, BLOCK_W)
    col_mask = cols < out_width
    in_col = cols - pad_width
    interior = col_mask & row_valid & (in_col >= 0) & (in_col < width)
    out_pixels = (((batch * out_frames + frame) * out_height + out_row) * out_width + cols) * channels
    if has_keep:
        keep_pixels = (
            batch * stride_keep_batch
            + (frame - keep_start) * stride_keep_frame
            + in_row * stride_keep_height
            + in_col * stride_keep_width
        )
    for c0 in range(0, channels, BLOCK_C):
        chans = c0 + tl.arange(0, BLOCK_C)
        chan_mask = chans < channels
        load_mask = interior[:, None] & chan_mask[None, :]
        values = tl.zeros([BLOCK_W, BLOCK_C], dtype=x_ptr.dtype.element_ty)
        if source_frame >= cache_frames:
            x_frame = source_frame - cache_frames
            x_base = x_ptr + batch * stride_x_batch + x_frame * stride_x_frame + in_row * stride_x_height
            values = tl.load(
                x_base + in_col[:, None] * stride_x_width + chans[None, :] * stride_x_channel,
                mask=load_mask,
                other=0,
            )
        else:
            if has_cache:
                if source_frame >= 0:
                    cache_base = (
                        cache_ptr
                        + batch * stride_cache_batch
                        + source_frame * stride_cache_frame
                        + in_row * stride_cache_height
                    )
                    values = tl.load(
                        cache_base + in_col[:, None] * stride_cache_width + chans[None, :] * stride_cache_channel,
                        mask=load_mask,
                        other=0,
                    )
        store_mask = col_mask[:, None] & chan_mask[None, :]
        tl.store(out_ptr + out_pixels[:, None] + chans[None, :], values, mask=store_mask)
        if has_keep:
            if frame >= keep_start:
                keep_offsets = keep_pixels[:, None] + chans[None, :] * stride_keep_channel
                tl.store(keep_ptr + keep_offsets, values, mask=load_mask)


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


def cat_pad_5d(
    x: torch.Tensor,
    cache_x: torch.Tensor | None,
    padding: list[int] | tuple[int, ...],
    keep_cache_frames: int = 0,
    *,
    channels_last_output: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse temporal concat, constant padding, and optional cache refresh.

    ``padding`` follows the Wan causal Conv3d convention
    ``(w_left, w_right, h_top, h_bottom, t_front, t_back)``. The output uses
    the same dense layout that the reference ``cat``/``pad`` path selects, or
    ``channels_last_3d`` when ``channels_last_output`` is set (a fused transpose
    for channels-first ``x``; the cache refresh still follows ``x``'s layout).
    An optional dense ``out`` buffer selects the output layout and avoids an
    allocation (used by spatial halo assembly).
    With ``keep_cache_frames > 0`` the last non-padding frames of the assembled input
    (without spatial padding) are also written to a second tensor that
    replaces the reference ``x[:, :, -CACHE_T:].clone()`` cache refresh.
    ``cache_x`` may use either layout. Unsupported inputs return ``None`` so
    callers can execute the reference implementation.
    """
    if len(padding) != 6:
        return None
    pad_width_left, pad_width_right, pad_height_top, pad_height_bottom, pad_front, pad_back = padding
    if any(value < 0 for value in padding):
        return None
    if pad_width_left != pad_width_right or pad_height_top != pad_height_bottom or pad_back != 0:
        return None
    if x.dim() != 5 or not on_kernel_device(x) or x.dtype not in _SUPPORTED_DTYPES:
        return None
    if keep_cache_frames < 0:
        return None

    channels_inner = suggests_channels_last(x) and (cache_x is None or suggests_channels_last(cache_x))
    out_channels_inner = channels_inner or channels_last_output
    cache_frames = 0
    if cache_x is not None:
        if (
            cache_x.dim() != 5
            or cache_x.dtype != x.dtype
            or cache_x.device != x.device
            or cache_x.shape[0] != x.shape[0]
            or cache_x.shape[1] != x.shape[1]
            or cache_x.shape[3:] != x.shape[3:]
        ):
            return None
        cache_frames = cache_x.shape[2]

    zero_front_frames = pad_front - cache_frames
    if zero_front_frames < 0:
        return None

    batch, channels, frames, height, width = x.shape
    out_frames = pad_front + frames
    out_height = height + 2 * pad_height_top
    out_width = width + 2 * pad_width_left
    keep_frames = min(keep_cache_frames, cache_frames + frames)
    shape = (batch, channels, out_frames, out_height, out_width)
    if out is None:
        out = torch.empty(
            shape,
            device=x.device,
            dtype=x.dtype,
            memory_format=torch.channels_last_3d if out_channels_inner else torch.contiguous_format,
        )
    else:
        if out.shape != shape or out.device != x.device or out.dtype != x.dtype:
            return None
        out_channels_inner = out.is_contiguous(memory_format=torch.channels_last_3d)
        if not out_channels_inner and not out.is_contiguous():
            return None
    if out.numel() == 0:
        return None

    if keep_frames:
        keep_arg = torch.empty(
            (batch, channels, keep_frames, height, width),
            device=x.device,
            dtype=x.dtype,
            memory_format=torch.channels_last_3d if channels_inner else torch.contiguous_format,
        )
    else:
        keep_arg = out

    if cache_x is None:
        cache_arg = x
        cache_strides = (0, 0, 0, 0, 0)
    else:
        cache_arg = cache_x
        cache_strides = cache_x.stride()

    common = (
        channels,
        frames,
        height,
        width,
        cache_frames,
        out_frames,
        out_height,
        out_width,
        zero_front_frames,
        pad_height_top,
        pad_width_left,
        out_frames - keep_frames,
        keep_frames,
    )
    with torch.get_device_module().device(x.device):
        if out_channels_inner:
            if channels_inner:
                block_c = min(_next_power_of_2(channels), 1024)
                block_w = max(1, _TILE_ELEMENTS // block_c)
            else:
                block_c = min(_next_power_of_2(channels), _TRANSPOSE_BLOCK)
                block_w = _TRANSPOSE_BLOCK
            width_blocks = triton.cdiv(out_width, block_w)
            grid = (batch * out_frames * out_height * width_blocks,)
            kernel = _cat_pad_pixels_kernel
            kernel[grid](
                x,
                cache_arg,
                out,
                keep_arg,
                *common,
                width_blocks,
                *x.stride(),
                *cache_strides,
                *keep_arg.stride(),
                has_cache=cache_x is not None,
                has_keep=keep_frames > 0,
                BLOCK_W=block_w,
                BLOCK_C=block_c,
                num_warps=_NUM_WARPS,
            )
        else:
            block_w = min(_next_power_of_2(out_width), _ROWS_BLOCK_W)
            rows_per_program = max(1, _TILE_ELEMENTS // block_w)
            row_blocks = triton.cdiv(out_height, rows_per_program)
            grid = (batch * channels * out_frames * row_blocks,)
            kernel = _cat_pad_rows_kernel
            kernel[grid](
                x,
                cache_arg,
                out,
                keep_arg,
                *common,
                row_blocks,
                *x.stride(),
                *cache_strides,
                has_cache=cache_x is not None,
                has_keep=keep_frames > 0,
                ROWS=rows_per_program,
                BLOCK_W=block_w,
                num_warps=_ROWS_NUM_WARPS,
            )

    if keep_cache_frames:
        return out, keep_arg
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
