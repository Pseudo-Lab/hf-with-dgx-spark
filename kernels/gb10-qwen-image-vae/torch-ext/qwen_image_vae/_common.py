# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-frame operations with kernel dispatch and PyTorch fallbacks."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import _kernels


def _rms(x, gamma, scale, silu, bias, exact_bf16):
    y = _kernels.rms_norm_channels_last(x, gamma, scale, silu=silu, bias=bias, exact_bf16=exact_bf16)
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
        padded = _kernels.pad_single_frame(x, layer._padding)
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


def _residual_conv(layer, x, *, frame_view, encoder):
    view = _frame_view(x) if frame_view else x.unsqueeze(2)
    layout = _kernels._plane_layout(view)
    if layout is None or (layout[0] == 1) != _kernels.suggests_channels_last(view):
        return _full_conv(layer, view, None, spatial=not encoder)
    return _conv(layer, x, None)


def _add_bias_residual(x, bias, skip, skip_bias):
    out = _kernels.add_bias_residual(x, bias, skip, skip_bias)
    if out is not None:
        return out
    if skip_bias is not None:
        skip = skip + skip_bias.view(1, -1, 1, 1)
    return x + bias.view(1, -1, 1, 1) + skip


def upsample_2x_forward(layer, x):
    """Use for nearest-neighbor layers configured for a 2x spatial scale."""
    if layer.mode not in ("nearest", "nearest-exact") or layer.scale_factor not in (2, (2, 2)):
        return type(layer).forward(layer, x)
    y = _kernels.upsample_nearest_2x(x)
    return type(layer).forward(layer, x) if y is None else y
