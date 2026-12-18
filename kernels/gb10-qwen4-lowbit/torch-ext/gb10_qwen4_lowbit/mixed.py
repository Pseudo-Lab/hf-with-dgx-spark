"""GB10 routed experts with either a cyclic W3 or a P4 payload per projection.

An expert has exactly one physical row. A warp uses the logical expert ID
for its output slot, and an immutable signed lookup only for its input
panel. The decode/capture path never rebuilds a reference or sorts by
precision. Long native grouped_mm inputs use a transient decoded matrix,
as with the original 3-bit and 4-bit models.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from . import checks, front, microscale, parity, refine, trellis, w3

NAMES = tuple(
    f"mixed_{kind}{part}"
    for kind in ("", "unrolled_", "tiles_", "one_", "short_", "mid_", "long_")
    for part in ("up", "down")
)


_UNROLLED = ContextVar("gb10_mixed_decode", default=False)


@contextmanager
def mixed_decode(enabled=True):
    """Use the short W3/P4 kernels when capturing graphs of 1..8 rows.

    Only applies to per-expert splits. No extra buffers or changed codes.
    Captured graphs keep their dispatch even after this context closes.
    """
    if type(enabled) is not bool:
        raise ValueError("Use a boolean for mixed decode")
    mark = _UNROLLED.set(enabled)
    try:
        yield
    finally:
        _UNROLLED.reset(mark)


def selection(bits):
    if (
        type(bits) not in (tuple, list)
        or len(bits) != 256
        or any(type(b) is not int or b not in (3, 4) for b in bits)
    ):
        raise ValueError("Use 256 W3/P4 choices")
    low = []
    high = []
    indices = []
    for i, b in enumerate(bits):
        indices.append(len(low) if b == 3 else ~len(high))
        (low if b == 3 else high).append(i)
    return low, high, indices


@torch.no_grad()
def select(cyclic, words, bits):
    """Subset two verified source projections. No two full banks survive."""
    low, high, indices = selection(bits)
    n, m, k = w3.validate(cyclic, transformed=True)
    if n != 256 or cyclic.bits != 3:
        raise ValueError("Expected all 256 interleaved cyclic W3 experts")
    dev = cyclic.low.device
    if not isinstance(words, torch.Tensor) or words.device.type not in ("cuda", "cpu"):
        raise ValueError("Expected the P4 payload")
    refine._tensor(
        words,
        microscale.validate_shape((n, m, k)),
        torch.int32,
        words.device,
        16 if words.is_cuda else 4,
    )
    if words.is_cuda and words.device != dev:
        raise ValueError("Use one GB10 device")
    if not high:
        return cyclic
    four = microscale.Expert((len(high), m, k), dev)
    four.low.copy_(
        words
        if not low
        else words.index_select(
            0, torch.tensor(high, dtype=torch.int64, device=words.device)
        )
    )
    four.fragment_words = True
    if not low:
        return four
    three = trellis.Expert((len(low), m, k), 3, 128, dev, cyclic=True)
    take = torch.tensor(low, dtype=torch.int64, device=dev)
    for field in ("low", "high", "scale", "column"):
        torch.index_select(getattr(cyclic, field), 0, take, out=getattr(three, field))
    three.bias = cyclic.bias
    three.fragment_words = True
    three.rust_w3 = True
    return Expert(three, four, indices)


class Expert(torch.nn.Module):
    """Private composite of two physically disjoint, individually checked banks."""

    bits = (3, 4)
    group = (128, 32)
    fragment_words = True

    def __init__(self, three, four, indices):
        super().__init__()
        n, m, k = w3.validate(three, transformed=True)
        if (
            type(four) is not microscale.Expert
            or four.check() != (256 - n, m, k)
            or not four.fragment_words
        ):
            raise ValueError("Different W3/P4 projections")
        if (
            type(indices) not in (list, tuple)
            or any(type(x) is not int for x in indices)
            or sorted(indices) != list(range(n - 256, n))
        ):
            raise ValueError("Expected a permutation of the signed physical IDs")
        self.shape = (256, m, k)
        self.three, self.four = three, four
        self.register_buffer(
            "lookup", torch.tensor(indices, dtype=torch.int32, device=three.low.device)
        )
        self.eval()
        self._storage = self.signature()
        self.check()

    @property
    def low(self):
        return self.three.low

    def signature(self):
        return (
            id(self.lookup),
            id(self.three),
            id(self.four),
            tuple(id(b) for b in self.three._buffers.values()),
            id(self.four.low),
            self.three.shape,
            self.four.shape,
        )

    def check(self):
        n, m, k = w3.validate(self.three, transformed=True)
        dev = self.low.device
        if not (
            self.signature() == self._storage
            and self.shape == (256, m, k)
            and self.bits == (3, 4)
            and self.group == (128, 32)
            and self.fragment_words is True
            and not self.training
            and not self.three.training
            and self.three.bits == 3
            and self.four.check() == (256 - n, m, k)
            and self.four.fragment_words
            and self.four.low.device == dev
            and checks.supported(dev)
        ):
            raise ValueError("Changed mixed projection storage")
        refine._tensor(self.lookup, (256,), torch.int32, dev, 4)
        return self.shape

    @property
    def nbytes(self):
        return sum(x.nbytes for x in self.buffers())

    def restore(self):
        self.check()
        n = self.three.shape[0]
        index = torch.where(self.lookup < 0, (~self.lookup) + n, self.lookup)
        data = torch.cat(
            (w3.audit_weights(self.three), microscale.audit_weights(self.four))
        )
        return data.index_select(0, index)

    def _run(self, kind, x, offsets, jobs, y, blocks, mode=0):
        _, m, k = self.shape
        side = "up" if k == 2048 else "down"
        name = "mixed_" + kind + side
        t = self.three
        dev = t.low.device
        warps = (2 if k == 2048 else 8) if not kind else 4
        if not kind and blocks <= 64 and _UNROLLED.get():
            name = "mixed_unrolled_" + side
            warps = 8 if k == 2048 else 4
        planes = 2 if kind == "long_" else 1
        front._hit(name)
        front._launch(
            parity._functions(dev)[name],
            planes * m // (16 * warps),
            32 * warps,
            x,
            t.low,
            t.high,
            t.scale,
            t.column,
            t.bias,
            self.four.low,
            microscale.tables(dev)[1],
            self.lookup,
            offsets,
            jobs,
            y,
            rows=blocks,
            control=t.shape[0] << 2 | mode,
        )

    def project(self, x, labels, *, mapped=None):
        _, m, k = self.check()
        dev = self.low.device
        slots = labels.numel()
        if not 8 <= slots <= 1024 or slots % 8:
            raise ValueError("Expected 1..128 sets of eight routes")
        refine._tensor(labels, labels.shape, torch.int64, dev, 8)
        refine._tensor(
            x, (slots // 8 if k == 2048 else slots, k), torch.bfloat16, dev, 4
        )
        out = x.new_empty((slots, m))
        kind = ""
        blocks = slots
        if mapped is not None and front._tile_shape(mapped, slots):
            if slots <= 128:
                raise ValueError("Expected a wide batch for 32-slot jobs")
            blocks = mapped.size(0)
            refine._tensor(mapped, (blocks, 33), torch.int32, dev, 4)
            kind = "tiles_"
        elif mapped is not None:
            refine._tensor(mapped, (slots, 9), torch.int32, dev, 4)
        jobs = labels if mapped is None else mapped
        self._run(kind, x, self.lookup, jobs, out, blocks, int(mapped is not None))
        return out

    def grouped(self, x, plan, *, clear=False):
        """Only consume the private sorted, bounds-checked schedules from this package."""
        _, m, k = self.check()
        dev = self.low.device
        offsets, jobs, sizes, mid, long = plan
        if not (
            mid == 32
            and long == 64
            and len(jobs) == 6
            and len(sizes) == 8
            and 0 < sizes[6] <= 32768 * 8
            and offsets.ndim == 1
            and 256 <= offsets.numel() <= 17 * 256
            and offsets.numel() % 256 == 0
        ):
            raise ValueError("Unexpected mixed expert schedule")
        refine._tensor(x, (sizes[6], k), torch.bfloat16, dev, 4)
        refine._tensor(offsets, offsets.shape, torch.int32, dev, 4)
        out = x.new_empty((x.size(0), m))
        if clear:
            out.zero_()
        for number, kind in zip(
            (0, 1, 2 if k == 2048 else 3, 4 if k == 2048 else 5),
            ("one_", "short_", "mid_", "long_"),
            strict=True,
        ):
            count = sizes[number]
            key = jobs[number]
            if type(count) is not int or not 0 <= count <= key.numel() or key.ndim != 1:
                raise ValueError("Invalid mixed job count")
            if count:
                refine._tensor(key, key.shape, torch.int32, dev, 4)
                self._run(kind, x, offsets, key, out, count)
        return out
