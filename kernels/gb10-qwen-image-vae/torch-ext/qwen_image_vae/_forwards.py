"""Single-frame forwards for compatible causal residual and attention blocks."""

import torch
import torch.nn.functional as F

from ._common import _add_bias_residual, _conv, _frame_view, _norm, _pointwise, _residual_conv, _spatial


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
    y = _residual_conv(a, y, frame_view=frame_view, encoder=encoder)
    y = _conv(b, _norm(layer.norm2, y, bias=a.bias, exact_bf16=encoder), None)
    return _add_bias_residual(y, b.bias, skip, skip_bias)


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
