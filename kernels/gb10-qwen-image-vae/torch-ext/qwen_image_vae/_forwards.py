"""Single-frame forwards for compatible causal residual and attention blocks."""

import torch
import torch.nn.functional as F

from . import _kernels
from ._common import _conv, _frame_view, _full_conv, _norm, _pointwise, _spatial


def upsample_2x_forward(layer, x):
    """Use for nearest-neighbor layers configured for a 2x spatial scale."""
    if layer.mode not in ("nearest", "nearest-exact") or layer.scale_factor not in (2, (2, 2)):
        return type(layer).forward(layer, x)
    y = _kernels.upsample_nearest_2x(x)
    return type(layer).forward(layer, x) if y is None else y


def _residual(layer, x, encoder):
    frame_view = x.ndim == 5
    if frame_view:
        x = x.squeeze(2)
    skip, skip_bias = x, None
    shortcut = layer.conv_shortcut
    if not isinstance(shortcut, torch.nn.Identity):
        skip = _pointwise(shortcut, x.unsqueeze(2), None).squeeze(2)
        skip_bias = shortcut.bias
    a, b = layer.conv1, layer.conv2
    y = _norm(layer.norm1, x, exact_bf16=encoder)
    view = _frame_view(y) if frame_view else y.unsqueeze(2)
    layout = _kernels._plane_layout(view)
    if layout is None or (layout[0] == 1) != _kernels.suggests_channels_last(view):
        y = _full_conv(a, view, None, spatial=not encoder)
    else:
        y = _conv(a, y, None)
    y = _conv(b, _norm(layer.norm2, y, bias=a.bias, exact_bf16=encoder), None)
    out = _kernels.add_bias_residual(y, b.bias, skip, skip_bias)
    if out is not None:
        return out
    if skip_bias is not None:
        skip = skip + skip_bias.view(1, -1, 1, 1)
    return y + b.bias.view(1, -1, 1, 1) + skip


def _attention(layer, x, encoder):
    b, c, h, w = x.shape
    qkv = _spatial(layer.to_qkv, _norm(layer.norm, x, silu=False, exact_bf16=encoder))
    qkv = qkv.reshape(b, 1, 3 * c, h * w).transpose(2, 3).contiguous()
    y = F.scaled_dot_product_attention(*qkv.chunk(3, dim=-1))
    return _frame_view(_spatial(layer.proj, y.squeeze(1).transpose(1, 2).reshape(b, c, h, w)) + x)


def _middle(block, x, encoder):
    x = _residual(block.resnets[0], x, encoder)
    for attn, resnet in zip(block.attentions, block.resnets[1:]):
        x = _attention(attn, x, encoder)
        x = _residual(resnet, x, encoder)
    return x
