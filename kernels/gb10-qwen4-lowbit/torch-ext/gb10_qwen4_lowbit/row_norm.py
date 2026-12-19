"""Fuse independent residual updates with the immediately following RMSNorm."""

import torch

from .residual_norm import _valid

NAME = "residual_decode"


def coalesce(parts, channels, device):
    """Join consecutive split views without copying other rows or any gaps."""
    if not (
        len(parts) in (4, 8, 12, 16)
        and all(_valid(t, device, (8, 1, channels)) for t in parts)
    ):
        raise ValueError("Expected contiguous groups of eight private BF16 rows")
    first = parts[0]
    storage = first.untyped_storage()
    start = first.data_ptr()
    step = first.nbytes
    end = start + step * len(parts)
    # Each viewed byte belongs to one of the input tensors. A distinct
    # allocation, a skipped row or a different ordering requires a copy.
    if not (
        storage.data_ptr() <= start
        and end <= storage.data_ptr() + storage.nbytes()
        and all(
            t.untyped_storage() is storage and t.data_ptr() == start + i * step
            for i, t in enumerate(parts)
        )
    ):
        return torch.cat(parts)
    return first.as_strided((8 * len(parts), 1, channels), (channels, channels, 1))


def project(binding, op, xs, ys, fs):
    weight = op.hc_norm.weight
    dev = weight.device
    if not (
        dev.type == "cuda"
        and torch.cuda.current_device() == dev.index
        and not torch.is_grad_enabled()
        and _valid(weight, dev, (8192,))
        and len(xs) == len(ys) == len(fs)
        and op.hc_norm.group_size == 2048
        and op.hc_norm.eps == 1e-6
    ):
        raise ValueError("Expected a frozen GB10 grouped RMSNorm and matching inputs")
    x = coalesce(xs, 8192, dev)
    y = coalesce(ys, 2048, dev)
    f = coalesce(fs, 4, dev)
    out, normalized = torch.empty_like(x), torch.empty_like(x)
    _, functions, launch = binding
    launch(functions[NAME], x.shape[0] * 4, 128, x, y, f, weight, out, normalized)
    return out.split(8), normalized
