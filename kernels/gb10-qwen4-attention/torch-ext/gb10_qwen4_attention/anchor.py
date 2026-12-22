"""Private QSA prefix reuse for consecutive calls on one inference stream."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import get_ident
from typing import NamedTuple

import torch

from . import membership
from .checks import qualified

_active = ContextVar("gb10_qsa_anchor", default=None)


class Hit(NamedTuple):
    layer: int
    tokens: int
    rows: int
    storage: int


class _Anchor(NamedTuple):
    packed: tuple
    result: torch.Tensor


def _common(fn, packed, prior):
    n = packed[-1].size(1)
    if n != prior[-1].size(1):
        return 0
    cut = packed[-1].new_full((1,), n)
    membership._launch(fn, n // 32, 128, *packed, *prior, cut, rows=16)
    start = int(cut.item())
    if start % 128 or not 0 <= start <= n:
        raise RuntimeError("Invalid matched QSA prefix")
    return start


def _compute(fns, packed, out, old=None, *, dispatch=False):
    n = packed[-1].size(1)
    start = 0 if old is None else _common(fns["common_qsa"], packed, old.packed)
    if start:
        out[:, :start].copy_(old.result[:, :start])
        if start < n:
            # Qualification of common_qsa itself must not enter a second
            # qualification while holding the same non-reentrant lock.
            from .prompt import _tail

            fn, width = (
                _tail(fns, out, n - start) if dispatch else (fns["attend_tail"], 32)
            )
            membership._launch(
                fn,
                (n - start) // width,
                128,
                *packed,
                out,
                rows=16,
                control=start,
            )
    else:
        from .prompt import _full

        # Qualification can run under a non-reentrant lock. Only the
        # production bank may activate a separately qualified variant.
        fn = fns["attend"]
        if dispatch:
            fn = _full(fn, out)
        membership._launch(fn, n // 32, 128, *packed, out, rows=16)
    return start


class _Bank:
    def __init__(self):
        self.entries = {}
        self.log = []
        self.owner = get_ident()
        self.stream = None
        self.closed = False

    def run(self, fns, layer, q, packed):
        if self.closed or get_ident() != self.owner:
            raise RuntimeError("Expired QSA bank or wrong thread")
        stream = torch.cuda.current_stream(q.device)
        if self.stream is None:
            self.stream = stream
        if self.stream != stream:
            raise RuntimeError("Keep QSA anchors on their original stream")
        n = q.size(-2)
        m = packed[-1].size(1)
        out = q.new_empty((1, m, 16, 256))
        old = self.entries.get(layer)
        start = _compute(fns, packed, out, old, dispatch=True)
        if old is None:
            # prep owns all four contiguous tensors. The returned result
            # may be overwritten by the caller, so keep a private copy.
            old = self.entries[layer] = _Anchor(packed, out.clone())
        storage = old.result.nbytes + sum(t.nbytes for t in old.packed)
        self.log.append(Hit(layer, n, min(start, n), storage))
        return out[:, :n]

    def clear(self):
        self.closed = True
        self.entries.clear()
        self.stream = None


@contextmanager
def reuse_qsa():
    """Keep the first eligible prompt's packed QSA inputs and outputs per layer.

    Scope this to one trusted caller on one thread and stream. Use it only
    with sufficient device memory, outside CUDA graph capture. Layer records
    include the matched token count and retained bytes. Each new prompt
    builds its own KV and indexer cache. No responses are retained.
    """
    if _active.get() is not None:
        raise RuntimeError("Do not nest QSA banks")
    bank = _Bank()
    mark = _active.set(bank)
    try:
        yield bank.log
    finally:
        bank.clear()
        _active.reset(mark)


def run(layer, q, k, v, bits):
    from .prompt import prep

    bank = _active.get()
    if (
        bank is None
        or type(layer) is not int
        or layer not in range(3, 40, 4)
        or torch.cuda.is_current_stream_capturing()
        or not qualified("common_qsa", q.device)
    ):
        return None
    fns = membership._loaded(q.device)
    if fns is None:
        return None
    return bank.run(fns, layer, q, prep(q, k, v, bits))


def check(device, gen):
    from .prompt import prep

    fns = membership._loaded(device)
    if fns is None:
        return False
    n = 2173
    q, k, v = (
        torch.randn(
            (1, n, h, 256), device=device, dtype=torch.bfloat16, generator=gen
        ).transpose(1, 2)
        for h in (16, 2, 2)
    )
    bits = torch.randint(
        0, 2**31 - 1, (n, 17), device=device, dtype=torch.int32, generator=gen
    )
    bits[:, 0] |= 1
    base = prep(q, k, v, bits)
    first = q.new_empty((1, 2176, 16, 256))
    _compute(fns, base, first)
    anchor = _Anchor(base, first)
    if _common(fns["common_qsa"], base, base) != 2176:
        return False
    # Change one bit in each of the four input planes, retaining earlier changes.
    for x, index, expect in (
        (v, (0, 1, 2172, 255), 2048),
        (q, (0, 15, 1891, 127), 1792),
        (bits, (1351, 7), 1280),
        (k, (0, 0, 217, 128), 128),
    ):
        raw = x if x.dtype == torch.int32 else x.view(torch.int16)
        raw[index].bitwise_xor_(1)
        packed = prep(q, k, v, bits)
        out, ref = torch.empty_like(first), torch.empty_like(first)
        _compute(fns, packed, ref)
        if _compute(fns, packed, out, anchor) != expect or not torch.equal(
            out.view(torch.int16), ref.view(torch.int16)
        ):
            return False
    return True
