"""Shared inference guards and compiled launch cache."""

from functools import cache

import torch
import triton

# On the expert path this is the number of flattened token rows.
BATCHES = (1, 2, 3, 4, 8)


@cache
def _backend(device):
    return (
        str(torch.__version__) == "2.14.1+cu130"
        and torch.version.git_version == "5c4886908584029761b579af026dcfb627c84070"
        and triton.__version__ == "3.8.0"
        and torch.cuda.get_device_capability(device) == (12, 1)
        and torch.cuda.get_device_name(device) == "NVIDIA GB10"
    )


def supported(x):
    return (
        x.is_cuda
        and x.device.index == torch.cuda.current_device()
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cuda")
        and not torch.compiler.is_compiling()
        and _backend(x.device)
    )


def tensor(x, device, dtype, shape):
    return (
        isinstance(x, torch.Tensor)
        and x.device == device
        and x.dtype == dtype
        and x.shape == shape
        and x.is_contiguous()
        and not x.is_neg()
    )
