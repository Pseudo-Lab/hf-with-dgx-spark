"""Inference adapter for Diffusers VAEs. No global model patches."""

from copy import copy, deepcopy
from types import MethodType, ModuleType

import torch
from torch import nn

_DEFAULTS = {}


def inference_enabled(vae):
    return not (
        vae.training
        or getattr(vae, "use_tiling", False)
        or getattr(vae, "use_slicing", False)
        or torch.is_autocast_enabled("cuda")
    )


def _replace_forwards(module, replacements, memo):
    if module is None:
        return None
    if id(module) in memo:
        return memo[id(module)]
    children = {
        name: _replace_forwards(child, replacements, memo)
        for name, child in module._modules.items()
    }
    replacement = replacements.get(type(module))
    result = module
    if replacement is not None or any(children[k] is not v for k, v in module._modules.items()):
        result = copy(module)
        result._modules = children
        if replacement is not None:
            result.forward = MethodType(replacement, result)
    memo[id(module)] = result
    return result


class VAEAdapter(nn.Module):
    """Override supports() for the model and kernel's input contract."""

    replacements = {}

    def __init__(self, vae, kernel):
        super().__init__()
        self.original = vae
        self.kernel = kernel
        self.training = vae.training
        if self.replacements:
            if vae.training:
                raise ValueError("Call eval() before replacing module forwards")
            view = _replace_forwards(vae, self.replacements, {})
            if view is vae:
                raise ValueError("No matching modules for the requested replacements")
            object.__setattr__(self, "_view", view)

    def __deepcopy__(self, memo):
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        if isinstance(self.kernel, ModuleType):
            memo[id(self.kernel)] = self.kernel
        clone.__setstate__(deepcopy(self.__getstate__(), memo))
        return clone

    def __setattr__(self, name, value):
        if name in ("use_tiling", "use_slicing"):
            setattr(self.original, name, value)
        else:
            super().__setattr__(name, value)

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
        return (
            not torch.is_grad_enabled()
            and not hasattr(vae, "_hf_hook")
            and inference_enabled(vae)
            and self.supports(operation, tensor)
        )

    def _sync_view_flags(self):
        for name in ("use_tiling", "use_slicing"):
            if hasattr(self.original, name):
                setattr(self._view, name, getattr(self.original, name))

    def _dispatch(self, operation, tensor, return_dict, args, kwargs):
        vae = self.original
        fast = getattr(self.kernel, operation + "_image", None)
        if not args and not kwargs and (fast is not None or self.replacements) and self._can_run(operation, tensor):
            if self.replacements:
                self._sync_view_flags()
            target = self._view if self.replacements else vae
            if fast is not None:
                return fast(target, tensor, return_dict=return_dict)
            return getattr(target, operation)(tensor, return_dict=return_dict)
        return getattr(vae, operation)(tensor, return_dict, *args, **kwargs)

    def encode(self, x, return_dict=True, *args, **kwargs):
        return self._dispatch("encode", x, return_dict, args, kwargs)

    def decode(self, z, return_dict=True, *args, **kwargs):
        return self._dispatch("decode", z, return_dict, args, kwargs)

    def forward(self, *args, **kwargs):
        if self.replacements and args and self._can_run("forward", args[0]):
            self._sync_view_flags()
            return self._view(*args, **kwargs)
        return self.original(*args, **kwargs)


class KLAdapter(VAEAdapter):
    """Compose encode and decode for VAEs with a Diffusers-style latent distribution."""

    def forward(self, sample, sample_posterior=False, return_dict=True, generator=None):
        if not self._can_run("encode", sample):
            return self.original(sample, sample_posterior, return_dict, generator)
        posterior = self.encode(sample).latent_dist
        z = posterior.sample(generator=generator) if sample_posterior else posterior.mode()
        return self.decode(z, return_dict=return_dict)


def kernelize_vae(vae, kernel=None, *, adapter=None):
    """Use the model's registered defaults or supply a matching kernel and adapter."""
    if isinstance(vae, VAEAdapter):
        if (kernel is None or kernel is vae.kernel) and (adapter is None or type(vae) is adapter):
            return vae
        raise ValueError("Pass the original VAE to change the kernel or adapter")

    if kernel is None and getattr(adapter, "replacements", None):
        return adapter(vae, None)
    if kernel is None or adapter is None:
        defaults = _DEFAULTS.get(type(vae))
        if defaults is None:
            raise TypeError("Provide both a kernel and an adapter for this VAE")
        default_kernel, default_adapter = defaults
        if kernel is None:
            kernel = default_kernel
        if adapter is None:
            adapter = default_adapter
    return adapter(vae, kernel)


def unkernelize_vae(vae):
    return vae.original if isinstance(vae, VAEAdapter) else vae
