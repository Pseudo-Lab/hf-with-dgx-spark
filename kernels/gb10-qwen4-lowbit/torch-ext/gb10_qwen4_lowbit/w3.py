"""Shared pair book and vector loads for cyclic W2 and W3 Qwen4 experts."""

import torch

from . import checks, fragments, front, parity, refine


def validate(w, *, transformed, allow_w2=False):
    shape = refine._check_base(w, fragments=transformed)
    if (
        type(allow_w2) is not bool
        or (w.bits == 2 and not allow_w2)
        or shape[1:] not in ((1024, 2048), (2048, 512))
        or getattr(w, "rust_w3", False) is not (transformed and w.bits == 3)
        or getattr(w, "rust_w2", False) is not (transformed and w.bits == 2)
        or not checks.supported(w.low.device)
        or (transformed and (w.low.data_ptr() % 16 or w.high.data_ptr() % 8))
    ):
        raise ValueError("Expected aligned cyclic W3 or enabled W2 projections on GB10")
    return shape


def _vectors(tensor, size):
    packed = tensor.view(torch.int32).view(-1, size, 32).transpose(1, 2)
    return packed.contiguous().view(torch.int16).view_as(tensor)


@torch.no_grad()
def transform(w, *, allow_w2=False):
    """Keep one copy. Group the four low and any high words of each lane."""
    validate(w, transformed=False, allow_w2=allow_w2)
    fragments.transform(w)

    w.low = _vectors(w.low, 4)
    if w.bits == 2:
        w.rust_w2 = True
    else:
        w.high = _vectors(w.high, 2)
        w.rust_w3 = True
    validate(w, transformed=True, allow_w2=allow_w2)
    return w


def project(x, w, labels, mapped=None, *, out=None, vectors=False):
    """Consume the private router jobs, including the small sorted prefill runs."""
    n, m, k = validate(w, transformed=True, allow_w2=True)
    dev = w.low.device
    sorted_rows = out is not None
    if type(vectors) is not bool or (
        vectors
        and (
            w.bits != 3
            or sorted_rows
            or mapped is None
            or labels.ndim != 2
            or labels.size(1) != 8
            or not 2 <= labels.size(0) <= 128
            or (labels.size(0) <= 16 and mapped.shape != (labels.numel(), 9))
            or (labels.size(0) > 16 and not front._tile_shape(mapped, labels.numel()))
            or w.bias.data_ptr() % 16
        )
    ):
        raise ValueError(
            "Expected vector W3 rows with aligned book and matching 8- or 32-slot jobs"
        )
    if sorted_rows:
        # Long sorted plans can place a two-row expert at the very end.
        # The map is int32, the control is u64, and the largest u32
        # element offset is (32768 * 8 * 2048 - 1), below 2**29.
        if mapped is None or out.ndim != 2 or not 1 <= out.size(0) <= 32768 * 8:
            raise ValueError("Expected sorted cyclic output and its job table")
        slots = out.size(0)
        jobs = mapped.size(0)
        if not 1 <= jobs <= 512:
            raise ValueError("Invalid sorted cyclic job count")
        refine._tensor(out, (slots, m), torch.bfloat16, dev, 2)
    else:
        slots = jobs = labels.numel()
        if not 8 <= slots <= 1024 or slots % 8:
            raise ValueError("Expected 1..128 top-eight cyclic routes")
        refine._tensor(labels, labels.shape, torch.int64, dev, 8)
        out = x.new_empty((slots, m))
    if mapped is not None:
        if not sorted_rows and front._tile_shape(mapped, slots):
            return front._packed_tiles(x, w, mapped, w.bias, out, vectors=vectors)
        refine._tensor(mapped, (jobs, 9), torch.int32, dev, 4)
    rows = slots // 8 if k == 2048 and not sorted_rows else slots
    refine._tensor(x, (rows, k), torch.bfloat16, dev, 16 if vectors else 4)
    prefix = "w3_vectors_" if vectors else f"w{w.bits}_"
    name = prefix + ("up" if k == 2048 else "down")
    warps = 4 if vectors else (2 if k == 2048 else 8)
    # Keep the existing compact pair book at small widths. Only change
    # blocks per projection, with the same number of independent warps.
    if name == "w3_up" and not sorted_rows and slots == 64 and front._W3_ROUTES.get():
        warps = 4
        front._hit("w3_up4")
    else:
        front._hit(name)
    front._launch(
        parity._functions(dev)[name],
        m // (16 * warps),
        32 * warps,
        x,
        w.low,
        w.low if w.bits == 2 else w.high,  # W2 never dereferences the high pointer.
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
    n, m, k = validate(w, transformed=True, allow_w2=True)
    dev = w.low.device
    raw = torch.empty((n, m, k), device=dev, dtype=torch.bfloat16)
    front._launch(
        parity._functions(dev)[f"w{w.bits}_restore"],
        n * m // 32,
        128,
        w.low,
        w.low if w.bits == 2 else w.high,  # W2 never dereferences the high pointer.
        w.scale,
        w.column,
        w.bias,
        raw,
        rows=k // 128,
    )
    return raw
