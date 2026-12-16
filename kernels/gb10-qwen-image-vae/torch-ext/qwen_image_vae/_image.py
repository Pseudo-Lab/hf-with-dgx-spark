"""Functional single-frame inference for Diffusers AutoencoderKLQwenImage."""

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLQwenImage
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import (
    QwenImageResample,
    QwenImageResidualBlock,
)
from diffusers.models.autoencoders.vae import DecoderOutput, DiagonalGaussianDistribution
from diffusers.models.modeling_outputs import AutoencoderKLOutput

from . import _movement as dm
from . import _norm as cl
from . import _upsample as up
from ._utils import suggests_channels_last


def _validate(vae, x, channels):
    if x.ndim != 5 or x.shape[2] != 1:
        raise ValueError("Expected [B, C, T, H, W] with T=1 for independent images")
    if x.shape[1] != channels or min(x.shape) < 1:
        raise ValueError(f"Expected a nonempty tensor with {channels} channels")
    if type(vae) is not AutoencoderKLQwenImage or vae.config.z_dim != 16 or vae.spatial_compression_ratio != 8:
        raise ValueError("Expected the 16-channel Qwen-Image VAE with 8x spatial compression")
    if vae.config.attn_scales or vae.config.input_channels != 3:
        raise ValueError("Expected the standard RGB Qwen-Image VAE without extra attention layers")
    if vae.training or vae.use_tiling or vae.use_slicing or torch.is_autocast_enabled("cuda"):
        raise ValueError("Use eval mode with tiling, slicing and autocast disabled")
    weight = vae.quant_conv.weight
    if not x.is_cuda or x.device != weight.device or x.dtype != weight.dtype:
        raise ValueError("Input and VAE must use the same CUDA device and dtype")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("Expected BF16, FP16 or FP32")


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
        padded = None if torch.compiler.is_compiling() else dm.cat_pad_5d(x, None, layer._padding)
        if padded is None:
            padded = F.pad(x, layer._padding)
        padding = 0
    else:
        padded = F.pad(x, (0, 0, 0, 0, 2, 0)).contiguous(memory_format=torch.channels_last_3d)
        padding = (0, 1, 1)
    return F.conv3d(padded, weight, bias, padding=padding).squeeze(2)


def _rms(x, gamma, scale, silu, bias, encoder):
    y = cl.rms_norm_channels_last(x, gamma, scale, silu=silu, bias=bias, exact_bf16=encoder)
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


def _norm(layer, x, *, silu=True, bias=None, encoder=False):
    fn = _compiled_rms if torch.compiler.is_compiling() else _rms
    return fn(x, layer.gamma, layer.scale, silu, bias, encoder)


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
    y = _norm(layer.norm1, x, encoder=encoder)
    view = _frame_view(y) if frame_view else y.unsqueeze(2)
    layout = dm._plane_layout(view)
    if layout is None or (layout[0] == 1) != suggests_channels_last(view):
        y = _full_conv(a, view, None, spatial=not encoder)
    else:
        y = _conv(a, y, None)
    y = _conv(b, _norm(layer.norm2, y, bias=a.bias, encoder=encoder), None)
    out = None if torch.compiler.is_compiling() else dm.add_bias_residual(y, b.bias, skip, skip_bias)
    if out is not None:
        return out
    if skip_bias is not None:
        skip = skip + skip_bias.view(1, -1, 1, 1)
    return y + b.bias.view(1, -1, 1, 1) + skip


def _attention(layer, x, encoder):
    b, c, h, w = x.shape
    qkv = _spatial(layer.to_qkv, _norm(layer.norm, x, silu=False, encoder=encoder))
    qkv = qkv.reshape(b, 1, 3 * c, h * w).transpose(2, 3).contiguous()
    y = F.scaled_dot_product_attention(*qkv.chunk(3, dim=-1))
    return _frame_view(_spatial(layer.proj, y.squeeze(1).transpose(1, 2).reshape(b, c, h, w)) + x)


def _middle(block, x, encoder):
    x = _residual(block.resnets[0], x, encoder)
    for attn, resnet in zip(block.attentions, block.resnets[1:]):
        x = _attention(attn, x, encoder)
        x = _residual(resnet, x, encoder)
    return x


def _encode_spatial(vae, pixels):
    enc = vae.encoder
    x = _full_conv(enc.conv_in, pixels, enc.conv_in.bias, spatial=True)
    for layer in enc.down_blocks:
        if isinstance(layer, QwenImageResidualBlock):
            x = _residual(layer, x, True)
        elif isinstance(layer, QwenImageResample):
            pad, conv = layer.resample
            x = _frame_view(_spatial(conv, pad(x)))
        else:
            raise ValueError("Unsupported encoder block in Qwen-Image VAE")
    x = _middle(enc.mid_block, x, True)
    x = F.silu(_norm(enc.norm_out, x, silu=False, encoder=True)).unsqueeze(2)
    x = _full_conv(enc.conv_out, x, enc.conv_out.bias, spatial=True)
    return _pointwise(vae.quant_conv, x.unsqueeze(2), vae.quant_conv.bias)


@torch.no_grad()
def encode_image(vae, pixels, return_dict=True):
    """Encode [B,3,1,H,W] to the full Qwen-Image posterior without temporal history."""
    _validate(vae, pixels, 3)
    if pixels.shape[-2] % 8 or pixels.shape[-1] % 8:
        raise ValueError("Pixel height and width must be multiples of 8")
    if pixels.dtype == torch.float32:
        moments = vae.quant_conv(vae.encoder(pixels, feat_cache=None))
    else:
        moments = _encode_spatial(vae, pixels)
    posterior = DiagonalGaussianDistribution(moments)
    return AutoencoderKLOutput(latent_dist=posterior) if return_dict else (posterior,)


def _decode_spatial(vae, latents):
    dec = vae.decoder
    x = _pointwise(vae.post_quant_conv, latents, vae.post_quant_conv.bias).squeeze(2)
    x = _conv(dec.conv_in, x, dec.conv_in.bias)
    x = _middle(dec.mid_block, x, False)
    for block in dec.up_blocks:
        for layer in block.resnets:
            x = _residual(layer, x, False)
        if block.upsamplers is not None:
            resize, conv = block.upsamplers[0].resample
            y = None if torch.compiler.is_compiling() else up.upsample_nearest_2x(x)
            x = _spatial(conv, resize(x) if y is None else y)
    x = _conv(dec.conv_out, _norm(dec.norm_out, x), dec.conv_out.bias)
    return x.unsqueeze(2)


@torch.no_grad()
def decode_image(vae, latents, return_dict=True):
    """Decode [B,16,1,h,w] into clamped RGB pixels without temporal history."""
    _validate(vae, latents, 16)
    if latents.dtype == torch.float32:
        x = vae.decoder(vae.post_quant_conv(latents), feat_cache=None)
    else:
        x = _decode_spatial(vae, latents)
    out = x.clamp(-1, 1)
    return DecoderOutput(sample=out) if return_dict else (out,)
