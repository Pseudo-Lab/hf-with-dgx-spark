"""Fuse independent residual updates with the immediately following RMSNorm."""

import torch

from .residual_norm import _valid

NAME = "residual_decode"


def coalesce(parts, channels, device, *, tile=8):
    """Join consecutive split views without copying other rows or any gaps."""
    if not (
        type(tile) is int
        and (
            (tile == 8 and len(parts) in (4, 8, 12, 16))
            or (tile == 16 and len(parts) in (2, 4, 8, 16, 32, 64))
        )
        and all(_valid(t, device, (tile, 1, channels)) for t in parts)
    ):
        raise ValueError("Expected private BF16 tiles with matching row counts")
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
    return first.as_strided((tile * len(parts), 1, channels), (channels, channels, 1))


def project(binding, op, xs, ys, fs, *, tile=8):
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
    x = coalesce(xs, 8192, dev, tile=tile)
    y = coalesce(ys, 2048, dev, tile=tile)
    f = coalesce(fs, 4, dev, tile=tile)
    out, normalized = torch.empty_like(x), torch.empty_like(x)
    _, functions, launch = binding
    launch(functions[NAME], x.shape[0] * 4, 128, x, y, f, weight, out, normalized)
    return out.split(tile), normalized


def check_rotary(op, device):
    """Batch only the frozen text RoPE. Reject dynamic frequencies or hooks."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRotaryEmbedding,
    )

    if not (
        type(op) is Qwen4MoeTextRotaryEmbedding
        and op.rope_type == "default"
        and "forward" not in vars(op)
        and "recomposition_frequencies" not in vars(op)
        and not op._forward_pre_hooks
        and not op._forward_hooks
        and not op.training
        and op.attention_scaling == 1.0
        and list(op.mrope_section) == [11, 11, 10]
        and op.inv_freq.device == device
        and op.inv_freq.shape == (32,)
        and op.inv_freq.dtype == torch.float32
        and torch.isfinite(op.inv_freq).all().item()
    ):
        raise ValueError("Expected the pinned text-only Qwen 4 rotary embedding")
