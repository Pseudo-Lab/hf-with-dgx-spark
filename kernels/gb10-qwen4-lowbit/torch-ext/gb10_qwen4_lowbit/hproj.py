"""Rust BF16 MMA projection for cyclic W3 experts with H16 corrections."""

import torch

from . import checks, fragments, front, parity


@torch.no_grad()
def transform(w):
    if type(w) is not parity.Coded or w.scheme != "h16" or w.bits != 3:
        raise ValueError("Expected cyclic W3 weights with H16 correction")
    _, m, k = w._check()
    if (m, k) not in ((1024, 2048), (2048, 512)) or not checks.supported(w.low.device):
        raise ValueError("Expected a GB10 expert projection")
    if not w.fragment_words:
        fragments.transform(w.base)
        w.fragment_words = True
    w._check()
    return w


def project(x, w, labels, *, mapped=None):
    """Read the private scheduler's order or one expert ID per output slot."""
    n, m, k = w._check()
    device = w.low.device
    slots = labels.numel()
    if (
        not w.fragment_words
        or w.scheme != "h16"
        or w.bits != 3
        or (m, k) not in ((1024, 2048), (2048, 512))
        or not 8 <= slots <= 1024
        or slots % 8
        or not checks.supported(device)
    ):
        raise ValueError("Unexpected H16 expert projection")
    tensor = parity.ref._tensor
    tensor(labels, labels.shape, torch.int64, device, 8)
    tensor(x, (slots // 8 if k == 2048 else slots, k), torch.bfloat16, device, 4)
    if mapped is not None:
        tensor(mapped, (slots, 9), torch.int32, device, 4)
    names = parity._functions(device)
    b = w.base
    output = x.new_empty((slots, m))
    warps = 4 if slots == 8 else 2
    name = "ph_up" if k == 2048 else "ph_down"
    front._hit(name)
    front._launch(
        names[name],
        m // (warps * 16),
        32 * warps,
        x,
        b.low,
        b.high,
        b.scale,
        b.column,
        b.bias,
        w.code,
        parity._book(device),
        labels if mapped is None else mapped,
        output,
        rows=slots,
        control=2 * n + int(mapped is not None),
    )
    return output
