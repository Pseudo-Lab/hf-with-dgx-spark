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

from ._adapter import KLAdapter, inference_enabled
from ._common import _conv, _frame_view, _full_conv, _norm, _pointwise, _spatial, upsample_2x_forward
from ._forwards import _middle, _residual


def input_error(vae, x, operation):
    channels = 3 if operation == "encode" else 16
    if x.ndim != 5 or x.shape[2] != 1:
        return "Expected [B, C, T, H, W] with T=1 for independent images"
    if x.shape[1] != channels or min(x.shape) < 1:
        return f"Expected a nonempty tensor with {channels} channels"
    if type(vae) is not AutoencoderKLQwenImage or vae.config.z_dim != 16 or vae.spatial_compression_ratio != 8:
        return "Expected the 16-channel Qwen-Image VAE with 8x spatial compression"
    if vae.config.attn_scales or vae.config.input_channels != 3:
        return "Expected the standard RGB Qwen-Image VAE without extra attention layers"
    weight = vae.quant_conv.weight
    if not x.is_cuda or x.device != weight.device or x.dtype != weight.dtype:
        return "Input and VAE must use the same CUDA device and dtype"
    if x.dtype not in (torch.bfloat16, torch.float16):
        return "Expected BF16 or FP16"
    if operation == "encode" and (x.shape[-2] % 8 or x.shape[-1] % 8):
        return "Pixel height and width must be multiples of 8"
    return None


def _validate(vae, x, operation):
    reason = input_error(vae, x, operation)
    if reason is not None:
        raise ValueError(reason)
    if not inference_enabled(vae):
        raise ValueError("Use eval mode with tiling, slicing and autocast disabled")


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
    x = F.silu(_norm(enc.norm_out, x, silu=False, exact_bf16=True)).unsqueeze(2)
    x = _full_conv(enc.conv_out, x, enc.conv_out.bias, spatial=True)
    return _pointwise(vae.quant_conv, x.unsqueeze(2), vae.quant_conv.bias)


@torch.no_grad()
def encode_image(vae, pixels, return_dict=True):
    """Encode [B,3,1,H,W] to the full Qwen-Image posterior without temporal history."""
    _validate(vae, pixels, "encode")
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
            x = _spatial(conv, upsample_2x_forward(resize, x))
    x = _conv(dec.conv_out, _norm(dec.norm_out, x), dec.conv_out.bias)
    return x.unsqueeze(2)


@torch.no_grad()
def decode_image(vae, latents, return_dict=True):
    """Decode [B,16,1,h,w] into clamped RGB pixels without temporal history."""
    _validate(vae, latents, "decode")
    x = _decode_spatial(vae, latents)
    out = x.clamp(-1, 1)
    return DecoderOutput(sample=out) if return_dict else (out,)


class QwenImageAdapter(KLAdapter):
    def supports(self, operation, tensor):
        return input_error(self.original, tensor, operation) is None
