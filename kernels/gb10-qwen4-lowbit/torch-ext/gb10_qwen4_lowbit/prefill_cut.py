"""Reproduce pinned split-K BF16 boundaries for the DeltaNet output projection.

This private operation is for an already qualified unpadded text prefill.
PyTorch can select new reductions when the device or build changes.
"""

import torch
import triton
import triton.language as tl

from .checks import supported


def span(length):
    """Per-request boundary on GB10. Reject all other shapes, including 17..32."""
    if type(length) is not int or not 33 <= length <= 128:
        raise ValueError("Use a qualified 33..128-token request")
    return 512 if length <= 64 else 832 if length <= 96 else 4096


@triton.jit
def _cut(X, W, Y, rows, SPAN: tl.constexpr, WIDTH: tl.constexpr):
    m = tl.program_id(0) * 64 + tl.arange(0, 64)
    n = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    saved = tl.full((64, WIDTH), 0, tl.bfloat16)
    # The last 832-wide partition has only 768 columns. Do not add a
    # padded K tile: even zero products can change signed zero behavior.
    for a in range(0, 4096, SPAN):
        acc = tl.full((64, WIDTH), 0.0, tl.float32)
        for b in range(a, tl.minimum(a + SPAN, 4096), 64):
            k = b + tl.arange(0, 64)
            x = tl.load(
                X + m[:, None] * 4096 + k[None, :], m[:, None] < rows, other=0.0
            )
            w = tl.load(W + n[None, :] * 4096 + k[:, None])
            acc = tl.dot(x, w, acc)
        saved = (acc + saved.to(tl.float32)).to(tl.bfloat16)
    tl.store(Y + m[:, None] * 2048 + n[None, :], saved, m[:, None] < rows)


def _eligible(t, device):
    return (
        t.device == device
        and t.layout == torch.strided
        and t.dtype == torch.bfloat16
        and t.is_contiguous()
        and not t.is_neg()
        and not t.requires_grad
        and t.data_ptr() % 16 == 0
    )


def project(x, w, width):
    """Private 2D, no alias with the output, group rows only within one span."""
    if not (
        type(width) is int
        and width in (512, 832)
        and x.ndim == 2
        and x.shape[1] == 4096
        and 1 <= x.size(0) <= 2048
        and w.shape == (2048, 4096)
        and supported(x.device)
        and _eligible(x, x.device)
        and _eligible(w, x.device)
    ):
        raise ValueError("Expected contiguous aligned GB10 prefill projection")
    y = x.new_empty((x.size(0), 2048))
    with torch.cuda.device(x.device):
        _cut[(triton.cdiv(x.size(0), 64), 32)](
            x,
            w,
            y,
            x.size(0),
            width,
            64,
            num_warps=4,
            num_stages=3,
            enable_fp_fusion=False,
        )
    return y


def packed(x, module, lengths, *, wide=False):
    """Reorder only complete contiguous rows and restore caller order."""
    w = getattr(module, "_gb10_prompt_weight", None)
    if w is None or x.shape != (1, sum(lengths), 4096):
        raise ValueError("A retained projection and a packed prompt are required")
    if type(wide) is not bool or not 1 <= sum(lengths) <= 2048:
        raise ValueError("A prefill tile can hold at most 2048 rows")
    groups = {}
    for i, n in enumerate(lengths):
        # Single-request BF16 GEMMs with 129..512 rows use the same
        # unsplit reduction as 97..128 in the pinned shape sweep.
        partition = 4096 if wide and type(n) is int and 129 <= n <= 512 else span(n)
        groups.setdefault(partition, []).append(i)
    parts = x.split(lengths, dim=1)
    outputs = [None] * len(lengths)
    for width, indices in groups.items():
        t = x if len(groups) == 1 else torch.cat([parts[i] for i in indices], dim=1)
        # An unsplit group stays unsplit when concatenated. Singletons
        # still use exactly the original linear operation.
        if width == 4096 or len(indices) == 1:
            scores = module(t)
        else:
            scores = project(t.view(-1, 4096), w, width).unsqueeze(0)
        ns = [lengths[i] for i in indices]
        for i, row in zip(indices, scores.split(ns, dim=1), strict=True):
            outputs[i] = row
    return outputs
