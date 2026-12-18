"""Exact rescore of rows retained by the grouped W4 exclusion bound.

These helpers take only the runner's private indices. The compressed target
is read directly. The secondary index never supplies a returned score.
"""

import torch

from . import checks, front, packing, parity, refine

M = 248320


def stamp(w):
    """Validate every source address before creating an immutable index."""
    if not (
        type(w) is packing.Packed
        and w.bits == 4
        and w.group == 32
        and w.shape == (97, 2560, 2048)
        and getattr(w, "lane_words", False) is True
        and not getattr(w, "fragment_words", False)
        and isinstance(w.low, torch.Tensor)
        and w.low.is_cuda
    ):
        raise ValueError("Use the affine W4 lane layout of the Qwen4 output head")
    dev = w.low.device
    signature = []
    for t, shape, dtype in (
        (w.low, (97, 2560, 256), torch.int32),
        (w.scale, (97, 2560, 64), torch.float16),
        (w.bias, (97, 2560, 64), torch.float16),
        (w.column, (97, 2048), torch.float16),
    ):
        refine._tensor(t, shape, dtype, dev, 4 if dtype == torch.int32 else 2)
        if t.is_inference() or not t.data_ptr():
            raise ValueError("Affine output weights must have version counters")
        signature.append((id(t), t.data_ptr(), dev, t._version))
    return tuple(signature)


def _project(index, x, ids, count=None):
    w = index.w
    if not index.fresh() or not checks.supported(w.low.device):
        raise ValueError(
            "The GB10 affine head changed after the screening index was built"
        )
    dev = w.low.device
    d = x.numel() // 2048
    if d not in (*range(1, 9), 16, 32) or x.numel() != 2048 * d or x.shape[-1] != 2048:
        raise ValueError("Expected 1..8, 16 or 32 rows of BF16 activations")
    refine._tensor(x, x.shape, torch.bfloat16, dev, 2)
    weights = w.low, w.scale, w.bias, w.column
    ops = parity._functions(dev)
    if count is None:
        refine._tensor(ids, (d,), torch.long, dev, 8)
        out = x.new_empty(d)
        front._hit("vocab4_seed")
        front._launch(ops["vocab4_seed"], d, 32, x, ids, *weights, out)
        return out
    refine._tensor(count, (), torch.int32, dev, 4)
    refine._tensor(ids, (d * M,), torch.int32, dev, 4)
    out = x.new_full((d, M), -torch.inf)
    front._hit("vocab4_score")
    front._launch(
        ops["vocab4_score"], 512, 128, x, ids, count, *weights, out, control=d
    )
    return out
