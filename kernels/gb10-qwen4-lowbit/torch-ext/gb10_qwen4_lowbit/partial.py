"""Keep H16 on selected W3 matrices without changing the base codes."""

import torch

from . import parity, refine
from .checks import PROJECTIONS


def normalize(mask):
    if (
        type(mask) not in (list, tuple)
        or len(mask) != 40
        or any(type(m) is not int or not 0 <= m < 4 for m in mask)
        or sum(mask) in (0, 120)
    ):
        raise ValueError("Expected a partial H16 mask of 40 two-bit integers")
    return tuple(mask)


def validate(layers, mask, *, portable, allow_w2=False):
    from .model import PackedExperts

    if type(allow_w2) is not bool or (allow_w2 and any(mask)):
        raise ValueError("W2 requires bare cyclic projections")
    if len(layers) != 40 or any(
        type(ex) is not PackedExperts or ex.training or ex._storage != ex._signature()
        for ex in layers
    ):
        raise ValueError("Use the original 40 packed Qwen4 expert blocks in eval mode")
    seen = set()
    for ex, entry in zip(layers, mask, strict=True):
        for w, flag, shape in zip((ex.up, ex.down), (2, 1), PROJECTIONS, strict=True):
            if entry & flag:
                if type(w) is not parity.Coded or w.scheme != "h16":
                    raise ValueError("Expected H16 at this projection")
                actual, base = w._check(), w.base
            else:
                actual = refine._check_base(
                    w, fragments=getattr(w, "fragment_words", False)
                )
                base = w
            if (
                actual != shape
                or (w.bits != 3 and not allow_w2)
                or (portable and getattr(w, "fragment_words", False))
                or id(base) in seen
            ):
                raise ValueError("Unexpected or shared W3 projection")
            seen.add(id(base))


@torch.no_grad()
def select_h16_(model, mask):
    """Permanently drop selected residuals from a portable full W3 + H16 model.

    Use before interleaving. A layer keeps down for bit 0 and gate/up for bit 1.
    The 40-entry mask must request both coded and uncoded projections. Keep the
    original portable checkpoint to experiment with a different mask.
    """
    mask = normalize(mask)
    if model.training or hasattr(model, "_gb10_h16_mask"):
        raise ValueError("Select once on a fresh portable H16 model in eval mode")
    experts = [layer.mlp.experts for layer in model.model.language_model.layers]
    # Validate every projection before releasing the first residual.
    validate(experts, (3,) * 40, portable=True)
    for ex, entry in zip(experts, mask, strict=True):
        if not entry & 2:
            ex.up = ex.up.base
        if not entry & 1:
            ex.down = ex.down.base
        ex._storage = ex._signature()
    model._gb10_h16_mask = mask
    return model
