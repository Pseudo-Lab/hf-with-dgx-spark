# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Adapted vLLM-Omni CUDA operations for single-device image inference."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as tldevice

_ROW_BLOCK_WIDTHS = (64, 128, 256)
_MAX_INT32 = 2**31 - 1
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_BLOCK_SIZE = 512
_TILE_ELEMENTS = 4096
_NUM_WARPS = 4
_ROWS_BLOCK_W = 256
_ROWS_NUM_WARPS = 8
_MAX_CHANNELS = 2048
_UPSAMPLE_TILE_ELEMENTS = 2048
_MAX_BLOCK_C = 1024
_HAS_INTERLEAVE = hasattr(tl, "interleave")


def on_kernel_device(x):
    return x.device.type == "cuda"


def suggests_channels_last(x: torch.Tensor) -> bool:
    """Whether ATen's ``Tensor.suggest_memory_format()`` is channels_last(_3d) for a 4D/5D ``x``.

    Port of ``c10::is_channels_last_strides_2d_s4``/``_3d_s5``, the heuristic that
    ``F.pad``, ``torch.cat`` and ``F.interpolate`` use to lay out their outputs.
    ``is_contiguous(memory_format=...)`` disagrees on ambiguous strides, e.g. a
    contiguous tensor whose only non-unit dimension is C, or a size-1 batch with a
    non-canonical stride, so bit-exact kernels must decide with this instead.
    """
    if x.layout != torch.strided or x.dim() not in (4, 5):
        return False
    sizes, strides = x.shape, x.stride()
    if strides[1] == 0:
        return False
    order = (1, 3, 2, 0) if x.dim() == 4 else (1, 4, 3, 2, 0)
    min_stride = 0
    for d in order:
        if sizes[d] == 0 or strides[d] < min_stride:
            return False
        if d == 0 and min_stride == strides[1]:
            return False
        min_stride = strides[d] * sizes[d] if sizes[d] > 1 else strides[d]
    return True


def _pick_block_width(width: int) -> int:
    """The column block (64/128/256) that pads ``width`` the least; ties go to the wider block."""
    best, best_padded = _ROW_BLOCK_WIDTHS[0], None
    for block in _ROW_BLOCK_WIDTHS:
        padded = -(-width // block) * block
        if best_padded is None or padded <= best_padded:
            best, best_padded = block, padded
    return best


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
    keeps the reference epilogue's roundings for BF16 (encoder only).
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


def _rms(x, gamma, scale, silu, bias, encoder):
    y = rms_norm_channels_last(x, gamma, scale, silu=silu, bias=bias, exact_bf16=encoder)
    if y is not None:
        return y
    if bias is not None:
        x = x + bias.view(1, -1, 1, 1)
    y = F.normalize(x.float(), dim=1).to(x.dtype) * scale * gamma.reshape(1, -1, 1, 1)
    return F.silu(y) if silu else y


# Keep the vendored runtime pointer check and BF16 Triton helper inside one operator.
@torch.library.custom_op(f"{__package__.replace('.', '_')}::rms", mutates_args=())
def _compiled_rms(x: torch.Tensor, gamma: torch.Tensor, scale: float, silu: bool,
                  bias: torch.Tensor | None, encoder: bool) -> torch.Tensor:
    return _rms(x, gamma, scale, silu, bias, encoder)


@_compiled_rms.register_fake
def _fake_rms(x, gamma, scale, silu, bias, encoder):
    return torch.empty_like(x)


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
    batch_offset = batch * 2 * height * out_row_stride
    for c0 in range(0, channels, BLOCK_C):
        chans = c0 + tl.arange(0, BLOCK_C)
        mask = (cols < width)[:, None] & (chans < channels)[None, :]
        values = tl.load(x_ptr + (x_row + cols[:, None] * stride_x_width + chans[None, :]), mask=mask, other=0)
        first = batch_offset + top * out_row_stride + left[:, None] * channels + chans[None, :]
        tl.store(out_ptr + first, values, mask=mask)
        tl.store(out_ptr + first + channels, values, mask=mask)
        tl.store(out_ptr + first + out_row_stride, values, mask=mask)
        tl.store(out_ptr + first + out_row_stride + channels, values, mask=mask)


def _launch_pixel_upsample(x: torch.Tensor, out: torch.Tensor) -> None:
    batch, channels, height, width = x.shape
    block_c = min(triton.next_power_of_2(channels), _MAX_BLOCK_C)
    block_w = max(1, _UPSAMPLE_TILE_ELEMENTS // block_c)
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
    if not _HAS_INTERLEAVE or x.dim() != 4 or not on_kernel_device(x) or x.dtype not in _SUPPORTED_DTYPES:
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
        rows_per_program = max(1, _UPSAMPLE_TILE_ELEMENTS // block_w)
        grid = (triton.cdiv(rows, rows_per_program),)
        with torch.get_device_module().device(x.device):
            kernel = _upsample2x_rows_kernel
            kernel[grid](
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
