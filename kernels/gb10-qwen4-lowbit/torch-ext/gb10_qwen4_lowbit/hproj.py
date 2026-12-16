"""Rust BF16 MMA projection for cyclic W3 experts with H16 corrections."""

from functools import cache

import torch

from . import checks, fragments, front, parity


@cache
def _table(device):
    """Correlations for each half of an order-32 signed Walsh row.

    The first 8192 words store the distance to each length-16 row.
    The next 8192 words cover the identity basis with 8x coefficients
    so that both modes can use the same power-of-two scale divisor.
    Entries 4*i..4*i+3 are the four lanes' values for code i. Within
    one word two adjacent coordinates are followed by those 8 later.
    """
    values = []
    masks = [sum(((i & j).bit_count() & 1) << i for i in range(16)) for j in range(16)]
    for direct in (False, True):
        for index in range(2048):
            word = parity._word(index)
            for lane in range(4):
                positions = (2 * lane, 2 * lane + 1, 2 * lane + 8, 2 * lane + 9)
                if direct:
                    # 32 - 2*distance is +8 or -8.
                    row = [12 + 8 * ((word >> j) & 1) for j in positions]
                else:
                    row = [(word ^ masks[j]).bit_count() for j in positions]
                values.append(sum(v << (8 * b) for b, v in enumerate(row)))
    return torch.tensor(values, dtype=torch.int32, device=device)


@torch.no_grad()
def transform(w, *, table=False, shared=False):
    if type(shared) is not bool or (table and shared):
        raise ValueError("Shared H16 and the Walsh table are separate paths")
    if type(table) is not bool:
        raise ValueError("Use a boolean table switch")
    if type(w) is not parity.Coded or w.scheme != "h16" or w.bits != 3:
        raise ValueError("Expected cyclic W3 weights with H16 correction")
    _, m, k = w._check()
    if (m, k) not in ((1024, 2048), (2048, 512)) or not checks.supported(w.low.device):
        raise ValueError("Expected a GB10 expert projection")
    if table:
        _table(w.low.device)
    if not w.fragment_words:
        fragments.transform(w.base)
        w.fragment_words = True
    w.h16_table = table
    w.h16_shared = shared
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
    if w.h16_shared:
        warps = 4
        name = "ps_up" if k == 2048 else "ps_down"
        book = parity._book(device)
    elif w.h16_table:
        warps = 4
        name = "pw_up" if k == 2048 else "pw_down"
        book = _table(device)
    else:
        name = "ph_up" if k == 2048 else "ph_down"
        book = parity._book(device)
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
        book,
        labels if mapped is None else mapped,
        output,
        rows=slots,
        control=2 * n + int(mapped is not None),
    )
    return output


@torch.inference_mode()
def audit_weights(w):
    """Emit the projection's rounded input pairs without running the MMA."""
    if type(w) is not parity.Coded or not w.fragment_words:
        raise ValueError("Expected interleaved H16 weights")
    n, m, k = w._check()
    device = w.low.device
    names = parity._functions(device)
    name = (
        "ps_restore" if w.h16_shared else "pw_restore" if w.h16_table else "ph_restore"
    )
    book = _table(device) if w.h16_table else parity._book(device)
    raw = torch.empty((n, m, k), device=device, dtype=torch.bfloat16)
    b = w.base
    front._launch(
        names[name],
        n * m // 32,
        128,
        b.low,
        b.high,
        b.scale,
        b.column,
        b.bias,
        w.code,
        book,
        raw,
        rows=k // 128,
    )
    return raw
