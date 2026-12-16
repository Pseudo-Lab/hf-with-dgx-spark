"""Inference adapter for Diffusers VAEs. No global model patches."""

import torch
from torch import nn

from . import _image


class VAEAdapter(nn.Module):
    """Override supports() for the model and kernel's input contract."""

    def __init__(self, vae, kernel):
        super().__init__()
        self.original = vae
        self.kernel = kernel
        self.training = vae.training

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "original":
                raise
            return getattr(self.original, name)

    def supports(self, operation, tensor):
        raise NotImplementedError

    def _can_run(self, operation, tensor):
        vae = self.original
        return (not vae.training and not torch.is_grad_enabled()
                and not torch.is_autocast_enabled("cuda")
                and not getattr(vae, "use_tiling", False) and not getattr(vae, "use_slicing", False)
                and not hasattr(vae, "_hf_hook") and self.supports(operation, tensor))

    def _dispatch(self, operation, tensor, return_dict, args, kwargs):
        vae = self.original
        fast = getattr(self.kernel, operation + "_image", None)
        if fast is not None and not args and not kwargs and self._can_run(operation, tensor):
            return fast(vae, tensor, return_dict=return_dict)
        return getattr(vae, operation)(tensor, return_dict, *args, **kwargs)

    def encode(self, x, return_dict=True, *args, **kwargs):
        return self._dispatch("encode", x, return_dict, args, kwargs)

    def decode(self, z, return_dict=True, *args, **kwargs):
        return self._dispatch("decode", z, return_dict, args, kwargs)

    def forward(self, *args, **kwargs):
        return self.original(*args, **kwargs)


class QwenImageAdapter(VAEAdapter):
    def supports(self, operation, tensor):
        vae = self.original
        weight = vae.quant_conv.weight
        if not (tensor.is_cuda and tensor.device == weight.device and tensor.dtype == weight.dtype
                and tensor.dtype in (torch.float16, torch.bfloat16)
                and tensor.ndim == 5 and tensor.shape[2] == 1 and min(tensor.shape) > 0
                and vae.config.z_dim == 16 and vae.spatial_compression_ratio == 8
                and vae.config.input_channels == 3 and not vae.config.attn_scales):
            return False
        if operation == "encode":
            return tensor.shape[1] == 3 and tensor.shape[-2] % 8 == tensor.shape[-1] % 8 == 0
        return tensor.shape[1] == 16

    def forward(self, sample, sample_posterior=False, return_dict=True, generator=None):
        if not self._can_run("encode", sample):
            return self.original(sample, sample_posterior, return_dict, generator)
        posterior = self.encode(sample).latent_dist
        z = posterior.sample(generator=generator) if sample_posterior else posterior.mode()
        return self.decode(z, return_dict=return_dict)


def kernelize_vae(vae, kernel=_image, *, adapter=None):
    """Wrap once. Additional architectures opt in with their own adapter class."""
    if isinstance(vae, VAEAdapter):
        if kernel is vae.kernel and (adapter is None or type(vae) is adapter):
            return vae
        raise ValueError("Pass the original VAE to change the kernel or adapter")
    if adapter is None:
        from diffusers import AutoencoderKLQwenImage
        if type(vae) is not AutoencoderKLQwenImage:
            raise TypeError("Provide an adapter for this VAE")
        adapter = QwenImageAdapter
    return adapter(vae, kernel)


def unkernelize_vae(vae):
    return vae.original if isinstance(vae, VAEAdapter) else vae
