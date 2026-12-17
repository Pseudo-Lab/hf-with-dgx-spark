# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-frame padding, normalization and convolution helpers for compatible VAEs."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as tldevice

from ._kernels import _NUM_WARPS, _SUPPORTED_DTYPES, on_kernel_device, suggests_channels_last

_TILE_ELEMENTS = 4096
_ROWS_BLOCK_W = 256
_ROWS_NUM_WARPS = 8
_MAX_CHANNELS = 2048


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


@triton.jit
def _normalize_channels_last(
    x, gamma, scale, eps, DTYPE: tl.constexpr, SILU: tl.constexpr, EXACT_BF16: tl.constexpr
):
    denom = tl.maximum(tl.sqrt(tl.sum(x * x, axis=1)), eps)
    if EXACT_BF16 and DTYPE == tl.bfloat16:
        v = tl.math.div_rn(x, denom[:, None]).to(DTYPE).to(tl.float32)
        v = (v * scale).to(DTYPE).to(tl.float32)
        v = (v * gamma[None, :]).to(DTYPE).to(tl.float32)
        v = (v + 0.0).to(DTYPE).to(tl.float32)
        if SILU:
            v = tl.math.div_rn(v, 1.0 + tldevice.exp(-v))
    else:
        inv_norm = 1.0 / denom
        v = x * inv_norm[:, None] * (gamma * scale)[None, :]
        if SILU:
            v = v / (1.0 + tl.exp(-v))
    return v.to(DTYPE)


@triton.jit
def _rms_norm_cl_kernel(
    X,
    GAMMA,
    BIAS,
    OUT,
    rows,
    scale,
    eps,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    SILU: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    EXACT_BF16: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P)
    col = tl.arange(0, BLOCK_C)
    row_mask = row < rows
    col_mask = col < C
    mask = row_mask[:, None] & col_mask[None, :]
    offsets = row[:, None] * C + col[None, :]

    dtype = X.dtype.element_ty
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(BIAS + col, mask=col_mask, other=0.0).to(tl.float32)
        x = (x + bias[None, :]).to(dtype).to(tl.float32)
    gamma = tl.load(GAMMA + col, mask=col_mask, other=0.0).to(tl.float32)
    v = _normalize_channels_last(x, gamma, scale, eps, dtype, SILU, EXACT_BF16)
    tl.store(OUT + offsets, v, mask=mask)


def _rows_view(x: torch.Tensor) -> torch.Tensor | None:
    """``(positions, C)`` view of a channels-last tensor, or ``None`` if it is not one."""
    channels = x.shape[1]
    if x.dim() == 5:
        if not x.is_contiguous(memory_format=torch.channels_last_3d):
            return None
        rows = x.permute(0, 2, 3, 4, 1).reshape(-1, channels)
    elif x.dim() == 4:
        if not x.is_contiguous(memory_format=torch.channels_last):
            return None
        rows = x.permute(0, 2, 3, 1).reshape(-1, channels)
    else:
        return None
    if rows.data_ptr() != x.data_ptr() or not rows.is_contiguous():
        return None
    return rows


def rms_norm_channels_last(
    x: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    *,
    silu: bool = False,
    bias: torch.Tensor | None = None,
    eps: float = 1e-12,
    exact_bf16: bool = False,
) -> torch.Tensor | None:
    """``F.normalize(x + bias, dim=1) * scale * gamma`` [then SiLU] for channels-last ``x`` (fast math), or ``None``.

    ``bias`` is an optional per-channel vector (the un-added bias of the
    convolution that produced ``x``); ``None`` skips the add. ``exact_bf16``
    keeps the reference epilogue's roundings for BF16 (when enabled).
    """
    if not on_kernel_device(x) or x.dtype not in _SUPPORTED_DTYPES:
        return None
    channels = x.shape[1]
    if channels < 2 or channels > _MAX_CHANNELS or x.numel() == 0:
        return None
    if gamma.numel() != channels or gamma.dtype is not x.dtype or gamma.device != x.device:
        return None
    if bias is not None and (
        bias.dim() != 1 or bias.numel() != channels or bias.device != x.device or bias.dtype not in _SUPPORTED_DTYPES
    ):
        return None
    x_rows = _rows_view(x)
    if x_rows is None:
        return None
    out = torch.empty_like(x)
    out_rows = _rows_view(out)
    if out_rows is None:
        return None
    rows = x_rows.shape[0]
    block_c = triton.next_power_of_2(channels)
    block_p = max(1, _TILE_ELEMENTS // block_c)
    grid = (triton.cdiv(rows, block_p),)

    with torch.get_device_module().device(x.device):
        kernel = _rms_norm_cl_kernel
        kernel[grid](
            x_rows,
            gamma.reshape(-1).contiguous(),
            x_rows if bias is None else bias.contiguous(),
            out_rows,
            rows,
            float(scale),
            float(eps),
            C=channels,
            BLOCK_C=block_c,
            SILU=silu,
            HAS_BIAS=bias is not None,
            EXACT_BF16=exact_bf16,
            BLOCK_P=block_p,
            num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
        )
    return out


def _rms(x, gamma, scale, silu, bias, exact_bf16):
    y = rms_norm_channels_last(x, gamma, scale, silu=silu, bias=bias, exact_bf16=exact_bf16)
    if y is not None:
        return y
    if bias is not None:
        x = x + bias.view(1, -1, 1, 1)
    y = F.normalize(x.float(), dim=1).to(x.dtype) * scale * gamma.reshape(1, -1, 1, 1)
    return F.silu(y) if silu else y


# Keep the vendored runtime pointer check and BF16 Triton helper inside one operator.
@torch.library.custom_op(f"{__package__.replace('.', '_')}::rms", mutates_args=())
def _compiled_rms(x: torch.Tensor, gamma: torch.Tensor, scale: float, silu: bool,
                  bias: torch.Tensor | None, exact_bf16: bool) -> torch.Tensor:
    return _rms(x, gamma, scale, silu, bias, exact_bf16)


@_compiled_rms.register_fake
def _fake_rms(x, gamma, scale, silu, bias, exact_bf16):
    return torch.empty_like(x)


def _spatial(layer, x):
    weight = layer.weight.to(memory_format=torch.channels_last)
    return F.conv2d(x, weight, layer.bias, layer.stride, layer.padding)


def _frame_view(x):
    return x.view(x.shape[0], 1, *x.shape[1:]).transpose(1, 2)


def _conv(layer, x, bias):
    weight = layer.weight[:, :, -1].contiguous(memory_format=torch.channels_last)
    return F.conv2d(x, weight, bias, padding=layer._padding[0])


def _pointwise(layer, x, bias):
    weight = layer.weight.to(memory_format=torch.channels_last_3d)
    return F.conv3d(x, weight, bias)


def _full_conv(layer, x, bias, *, spatial):
    weight = layer.weight.contiguous(memory_format=torch.channels_last_3d)
    if spatial:
        padded = pad_single_frame(x, layer._padding)
        if padded is None:
            padded = F.pad(x, layer._padding)
        padding = 0
    else:
        padded = F.pad(x, (0, 0, 0, 0, 2, 0)).contiguous(memory_format=torch.channels_last_3d)
        padding = (0, 1, 1)
    return F.conv3d(padded, weight, bias, padding=padding).squeeze(2)


def _norm(layer, x, *, silu=True, bias=None, exact_bf16=False):
    fn = _compiled_rms if torch.compiler.is_compiling() else _rms
    return fn(x, layer.gamma, layer.scale, silu, bias, exact_bf16)
