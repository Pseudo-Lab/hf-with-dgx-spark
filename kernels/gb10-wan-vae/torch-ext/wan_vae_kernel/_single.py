# SPDX-License-Identifier: Apache-2.0
"""Single-frame Wan2.1 decoder with a shared parameter tree."""

from copy import copy
from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d, WanResidualBlock, WanUpsample
from triton.language.extra.cuda import libdevice

from ._omni import add_bias_residual, upsample_nearest_2x
from ._ops import add_op_namespace_prefix


def _denominator(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(x, dim=1, keepdim=True, dtype=torch.float32).clamp_min_(1e-12).contiguous()


_reduction = torch.library.custom_op(add_op_namespace_prefix("reduction"), mutates_args=())(_denominator)


@_reduction.register_fake
def _fake_reduction(x):
    return x.new_empty((x.shape[0], 1, *x.shape[2:]), dtype=torch.float32)


@torch.library.custom_op(add_op_namespace_prefix("strided_norm"), mutates_args=())
def _strided_norm(x: torch.Tensor, gamma: torch.Tensor, scale: float, silu: bool) -> torch.Tensor:
    y = F.normalize(x.float(), dim=1).to(x.dtype) * scale * gamma + 0.0
    return F.silu(y) if silu else y


@_strided_norm.register_fake
def _fake_strided_norm(x, gamma, scale, silu):
    return torch.empty_like(x)


def _projection(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    y = F.conv2d(x, weight, bias)
    return y.contiguous() if x.shape[0] == 1 else y.contiguous(memory_format=torch.channels_last)


_compiled_projection = torch.library.custom_op(add_op_namespace_prefix("projection"), mutates_args=())(_projection)
_compiled_projection.register_fake(_projection)


def _project(layer, x):
    if torch.compiler.is_compiling():
        return _compiled_projection(x, layer.weight, layer.bias)
    return F.conv2d(x, layer.weight, layer.bias)


@triton.jit
def _norm_silu(X, D, G, OUT, scale, sx0, sx1, C: tl.constexpr, size, BLOCK: tl.constexpr):
    plane = tl.program_id(0).to(tl.int64)
    b, c = plane // C, plane % C
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = i < size
    dtype = X.dtype.element_ty
    x = tl.load(X + b * sx0 + c * sx1 + i, mask=mask, other=0).to(tl.float32)
    d = tl.load(D + b * size + i, mask=mask, other=1.0)
    g = tl.load(G + c).to(tl.float32)
    a = tl.math.div_rn(x, d).to(dtype).to(tl.float32)
    a = (a * tl.cast(scale, tl.float32)).to(dtype).to(tl.float32)
    a = (a * g).to(dtype).to(tl.float32)
    a = (a + 0.0).to(dtype).to(tl.float32)
    v = tl.math.div_rn(a, 1.0 + libdevice.exp(-a)).to(dtype)
    tl.store(OUT + plane * size + i, v, mask=mask)


def _activate(norm, x):
    b, c, _, h, w = x.shape
    grid = (b * c, triton.cdiv(h * w, 1024))
    if x.stride()[-2:] != (w, 1) or grid[1] > 65535 or grid[0] >= 2**31:
        return _strided_norm(x, norm.gamma, float(norm.scale), True).contiguous()
    d = _reduction(x) if torch.compiler.is_compiling() else _denominator(x)
    out = x.new_empty(x.shape)
    with torch.cuda.device(x.device):
        _norm_silu[grid](x, d, norm.gamma, out, float(norm.scale), *x.stride()[:2], c, h * w, 1024,
                         num_warps=4, enable_fp_fusion=False)
    return out


def _attention_norm(norm, x):
    return _strided_norm(x, norm.gamma, float(norm.scale), False)


def _edge(layer, x, cache_x=None):
    x = F.pad(x, (1, 1, 1, 1, 0, 0)).contiguous()
    return F.conv3d(x, layer.weight[:, :, 2:].contiguous(), layer.bias)


def _residual(block, x, feat_cache=None, feat_idx=None):
    shortcut = block.conv_shortcut
    if isinstance(shortcut, WanCausalConv3d):
        h = F.conv3d(x, shortcut.weight)
        h_bias = shortcut.bias
    else:
        h, h_bias = shortcut(x), None
    a, b = block.conv1, block.conv2
    x = F.conv3d(_activate(block.norm1, x), a.weight[:, :, 2:].contiguous(), a.bias, padding=(0, 1, 1))
    x = F.conv3d(_activate(block.norm2, x), b.weight[:, :, 2:].contiguous(), padding=(0, 1, 1))
    result = add_bias_residual(x, b.bias, h, h_bias)
    if result is not None:
        return result
    if b.bias is not None:
        x = x + b.bias.view(1, -1, 1, 1, 1)
    if h_bias is not None:
        h = h + h_bias.view(1, -1, 1, 1, 1)
    return x + h


def _upsample(layer, x):
    out = upsample_nearest_2x(x)
    return WanUpsample.forward(layer, x) if out is None else out


def _view(module):
    view = copy(module)
    view._modules = {k: _view(m) if m is not None else None for k, m in module._modules.items()}
    if isinstance(view, WanResidualBlock):
        view.forward = MethodType(_residual, view)
    elif isinstance(view, WanUpsample):
        view.forward = MethodType(_upsample, view)
    return view


def single_frame_decoder(decoder):
    view = _view(decoder)
    for layer in (view.conv_in, view.conv_out):
        layer.forward = MethodType(_edge, layer)
    for attention in view.mid_block.attentions:
        attention.norm.forward = MethodType(_attention_norm, attention.norm)
        attention.proj.forward = MethodType(_project, attention.proj)
    view.norm_out.forward = MethodType(_activate, view.norm_out)
    view.nonlinearity = torch.nn.Identity()
    return view
