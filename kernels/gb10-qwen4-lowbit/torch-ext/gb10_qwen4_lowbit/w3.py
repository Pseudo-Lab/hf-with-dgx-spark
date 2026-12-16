"""Shared pair book and vector loads for cyclic W3 Qwen4 experts."""

import torch

from . import checks, fragments, front, parity, refine


def validate(w, *, transformed):
    shape = refine._check_base(w, fragments=transformed)
    if (
        w.bits != 3
        or shape[1:] not in ((1024, 2048), (2048, 512))
        or getattr(w, "rust_w3", False) is not transformed
        or not checks.supported(w.low.device)
        or (transformed and (w.low.data_ptr() % 16 or w.high.data_ptr() % 8))
    ):
        raise ValueError("Expected aligned cyclic W3 projections on GB10")
    return shape


def _vectors(tensor, size):
    packed = tensor.view(torch.int32).view(-1, size, 32).transpose(1, 2)
    return packed.contiguous().view(torch.int16).view_as(tensor)


@torch.no_grad()
def transform(w):
    """Keep one copy. Group the four low and two high words of each lane."""
    validate(w, transformed=False)
    fragments.transform(w)

    w.low, w.high = _vectors(w.low, 4), _vectors(w.high, 2)
    w.rust_w3 = True
    validate(w, transformed=True)
    return w


def project(x, w, labels, mapped=None, *, out=None):
    """Consume the private router jobs, including the small sorted prefill runs."""
    n, m, k = validate(w, transformed=True)
    dev = w.low.device
    sorted_rows = out is not None
    if sorted_rows:
        if mapped is None or out.ndim != 2 or not 1 <= out.size(0) <= 65536:
            raise ValueError("Expected sorted W3 output and its job table")
        slots = out.size(0)
        jobs = mapped.size(0)
        if not 1 <= jobs <= 512:
            raise ValueError("Invalid sorted W3 job count")
        refine._tensor(out, (slots, m), torch.bfloat16, dev, 2)
    else:
        slots = jobs = labels.numel()
        if not 8 <= slots <= 1024 or slots % 8:
            raise ValueError("Expected 1..128 top-eight W3 routes")
        refine._tensor(labels, labels.shape, torch.int64, dev, 8)
        out = x.new_empty((slots, m))
    if mapped is not None:
        refine._tensor(mapped, (jobs, 9), torch.int32, dev, 4)
    rows = slots // 8 if k == 2048 and not sorted_rows else slots
    refine._tensor(x, (rows, k), torch.bfloat16, dev, 4)
    name = "w3_up" if k == 2048 else "w3_down"
    warps = 2 if k == 2048 else 8
    front._hit(name)
    front._launch(
        parity._functions(dev)[name],
        m // (16 * warps),
        32 * warps,
        x,
        w.low,
        w.high,
        w.scale,
        w.column,
        w.bias,
        labels if mapped is None else mapped,
        out,
        rows=jobs,
        control=(slots << 12)
        | (n << 2)
        | (int(sorted_rows) << 1)
        | int(mapped is not None),
    )
    return out


@torch.inference_mode()
def audit_weights(w):
    """Recover exactly the BF16 operand pairs seen by MMA, outside generation."""
    n, m, k = validate(w, transformed=True)
    dev = w.low.device
    raw = torch.empty((n, m, k), device=dev, dtype=torch.bfloat16)
    front._launch(
        parity._functions(dev)["w3_restore"],
        n * m // 32,
        128,
        w.low,
        w.high,
        w.scale,
        w.column,
        w.bias,
        raw,
        rows=k // 128,
    )
    return raw
