"""Single-frame inference for Diffusers AutoencoderKLWan."""

from functools import partial
from importlib.util import find_spec

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

__all__ = ["enable", "disable"]
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _supported(vae, weight):
    from diffusers.models.autoencoders.autoencoder_kl_wan import (
        WanCausalConv3d,
        WanResidualBlock,
        WanRMS_norm,
        WanUpsample,
    )

    if (
        not weight.is_cuda
        or weight.dtype not in _DTYPES
        or torch.cuda.get_device_capability(weight.device) not in ((10, 0), (12, 1))
        or find_spec("triton") is None
        or vae.config.patch_size is not None
        or vae.config.is_residual
        or vae.spatial_compression_ratio != 8
        or vae.post_quant_conv.in_channels != 16
        or vae.decoder.conv_out.out_channels != 3
        or tuple(vae.decoder.temperal_upsample) != (True, True, False)
        or type(vae.decoder.nonlinearity) is not torch.nn.SiLU
        or hasattr(vae, "_hf_hook")
    ):
        return False
    if any(p.device != weight.device or p.dtype != weight.dtype for p in vae.decoder.parameters()):
        return False
    convs = [vae.decoder.conv_in, vae.decoder.conv_out]
    for m in vae.decoder.modules():
        if "forward" in vars(m) or hasattr(m, "_hf_hook") or m._forward_hooks or m._forward_pre_hooks:
            return False
        if isinstance(m, WanResidualBlock):
            if type(m.nonlinearity) is not torch.nn.SiLU:
                return False
            shortcut = m.conv_shortcut
            if type(shortcut) is not torch.nn.Identity and not (
                type(shortcut) is WanCausalConv3d and shortcut.kernel_size == (1, 1, 1)
                and shortcut.stride == (1, 1, 1) and not any(shortcut._padding) and shortcut.groups == 1
            ):
                return False
            convs.extend((m.conv1, m.conv2))
        if isinstance(m, WanRMS_norm) and not (m.channel_first and isinstance(m.bias, float) and m.bias == 0):
            return False
        if isinstance(m, WanUpsample) and (m.scale_factor != (2.0, 2.0) or m.mode != "nearest-exact"):
            return False
    return len(convs) == 30 and all(
        type(m) is WanCausalConv3d
        and m.kernel_size == (3, 3, 3)
        and tuple(m._padding) == (1, 1, 1, 1, 2, 0)
        and m.stride == m.dilation == (1, 1, 1)
        and m.groups == 1
        for m in convs
    )


def _decode(vae, decoder, device, z, return_dict=True):
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan, DecoderOutput

    if (
        vae.training
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or vae.use_tiling
        or vae.use_slicing
        or z.ndim != 5
        or z.shape[1:3] != (16, 1)
        or min(z.shape) < 1
        or not z.is_contiguous()
        or z.dtype not in _DTYPES
        or z.dtype != vae.post_quant_conv.weight.dtype
        or z.device != device
        or z.device != vae.post_quant_conv.weight.device
    ):
        return AutoencoderKLWan._decode(vae, z, return_dict=return_dict)

    x = vae.post_quant_conv(z)
    if z.shape[-2:] == (1, 1):
        with sdpa_kernel(SDPBackend.MATH):
            out = decoder(x, feat_cache=None, feat_idx=[0], first_chunk=True)
    else:
        out = decoder(x, feat_cache=None, feat_idx=[0], first_chunk=True)
    out = out.clamp(-1, 1)
    return DecoderOutput(sample=out) if return_dict else (out,)


def enable(vae):
    """Attach to a loaded CUDA VAE in place. Leave unsupported models untouched."""
    from diffusers import AutoencoderKLWan

    if type(vae) is not AutoencoderKLWan or "_decode" in vars(vae):
        return vae
    weight = vae.post_quant_conv.weight
    if not _supported(vae, weight):
        return vae
    from ._single import single_frame_decoder

    vae._decode = partial(_decode, vae, single_frame_decoder(vae.decoder), weight.device)
    return vae


def disable(vae):
    """Restore the instance's original decode path, leaving other patches alone."""
    handler = vars(vae).get("_decode")
    if isinstance(handler, partial) and handler.func is _decode:
        del vae._decode
    return vae
