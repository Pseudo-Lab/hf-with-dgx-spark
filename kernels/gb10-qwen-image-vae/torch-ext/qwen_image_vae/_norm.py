# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Adapted vLLM-Omni CUDA operations for single-device image inference."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as tldevice

from ._utils import on_kernel_device

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_CHANNELS = 2048
_TILE_ELEMENTS = 4096
_NUM_WARPS = 4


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
