"""One signed BF16 pair per entry. The compressed words have no scales.

Bits 0..15 hold four low nibbles, 16..23 hold four high pairs at
3.5 bits, and 24..27 select the table. Unused bits are ignored.
"""

import torch

from . import lane_tables as lane
from . import refine


def _levels(levels):
    if not isinstance(levels, torch.Tensor) or levels.shape not in (
        (16, 16, 2),
        (16, 64, 2),
    ):
        raise ValueError("Use 16 BF16 tables of 16 or 64 pairs")
    refine._tensor(levels, levels.shape, torch.bfloat16, levels.device, 2)
    if levels.device.type not in ("cpu", "cuda") or not bool((levels.abs() <= 8).all()):
        raise ValueError("Expected finite pairs in [-8,8]")
    return 2 if levels.size(1) == 16 else 3


@torch.no_grad()
def reference(raw, levels):
    """Decode canonical words without using the tiled layout or CUDA Rust."""
    n, m, k = lane._shape(raw)
    bits = _levels(levels)
    if raw.device != levels.device:
        raise ValueError("Place codes and tables together")
    shifts = torch.arange(4, device=raw.device, dtype=torch.int32)
    out = levels.new_empty(n, m, k)
    for src, dst in zip(raw.split(2), out.split(2), strict=True):
        row = src.reshape(-1, 4, 1)
        tag = (row >> 24) & 15
        ix = (row >> (4 * shifts)) & 15
        if bits == 3:
            ix |= ((row >> (16 + 2 * shifts)) & 3) << 4
        val = levels[tag.long(), ix.long()]
        dst.copy_(val.transpose(1, 2).reshape_as(dst))
    return out


class Encoder:
    """Construct both a compact and a 32-bit carrier from one shared book."""

    def __init__(self, levels):
        if not isinstance(levels, torch.Tensor):
            raise TypeError("Expected a BF16 tensor")
        lane._ready(levels.device)
        self.bits = _levels(levels)
        self.table = levels.clone().view(torch.int32).flatten()

    def _check(self, dev):
        if type(self.bits) is not int or self.bits not in (2, 3):
            raise ValueError("Invalid pair width")
        refine._tensor(
            self.table, (256 if self.bits == 2 else 1024,), torch.int32, dev, 8
        )

    def encode(self, x):
        """Compute pair indices and book IDs. Call once, outside capture."""
        if not isinstance(x, torch.Tensor) or x.ndim != 3:
            raise ValueError("Pass expert, row, column")
        n, m, k = x.shape
        dev = x.device
        lane._ready(dev)
        if not (
            1 <= n <= 256 and k in (512, 2048) and 1 <= m <= 2097152 // k and m <= 2048
        ):
            raise ValueError("Invalid assignment size")
        refine._tensor(x, (n, m, k), torch.bfloat16, dev, 2)
        self._check(dev)
        lo, hi = torch.aminmax(x)
        if not bool((lo >= -8) & (hi <= 8)):
            raise ValueError("Expected finite BF16 weights in [-8,8]")
        raw = x.new_empty((n, m, k // 8), dtype=torch.int32)
        lane._op(
            dev,
            f"pair{10 * self.bits + 5}_assign",
            x.numel() // 64,
            128,
            x,
            self.table,
            raw,
        )
        return raw

    def pack(self, raw, *, padded=False):
        shape = lane._shape(raw)
        dev = raw.device
        lane._ready(dev)
        if type(padded) is not bool:
            raise ValueError("Invalid storage mode")
        self._check(dev)
        mode = 4 if padded else self.bits
        planes = raw.numel() // 4
        words = raw.new_empty(planes * 4 if padded else planes * mode + planes // 2)
        lane._op(
            dev,
            "pair_pack",
            planes // 128,
            128,
            raw,
            words,
            control=mode * 2 + int(shape[2] == 2048),
        )
        table = self.table
        if padded and self.bits == 2:
            # Ignore all high selector bits even for a noncanonical input.
            table = table.view(16, 16).repeat(1, 4).flatten()
        return lane.Projection(shape, self.bits, words, table, padded, pairs=True)
