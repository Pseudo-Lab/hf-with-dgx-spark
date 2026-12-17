"""Bounded, exact prefix checkpoints for one-stream Gated DeltaNet inference."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from threading import get_ident
from typing import NamedTuple

import torch

from . import checkpoint, chunk_scan, membership
from .checks import qualified

_active = ContextVar("gb10_delta_prefix", default=None)


class Record(NamedTuple):
    layer: int
    tokens: int
    rows: int
    storage: int
    action: str


class _Entry(NamedTuple):
    inputs: tuple
    out: torch.Tensor | checkpoint.Packed
    state: torch.Tensor

    @property
    def nbytes(self):
        return sum(t.nbytes for t in (*self.inputs, self.out, self.state))


def _storage(p, compact=False):
    """Minimum bytes. Exception lists and raw fallback are charged on save."""
    bf16 = (8192 + 4096) * (3 if compact else 4) // 2
    return (bf16 + 2 * 32 * 4 + 32 * 2) * p + 32 * 128 * 128 * 4


def _qkv(q, k, v):
    # Outer prefill already checked shape and dtype. Reconstruct exactly
    # the projection slice from conv._run, never unowned gaps between views.
    base = q.untyped_storage().data_ptr()
    if (
        any(x.stride()[1:] != (8192, 128, 1) for x in (q, k, v))
        or any(x.untyped_storage().data_ptr() != base for x in (k, v))
        or q.data_ptr() % 16
        or k.data_ptr() != q.data_ptr() + 4096
        or v.data_ptr() != q.data_ptr() + 8192
    ):
        return None
    return q.as_strided((q.size(1), 8192), (8192, 1))


def _matches(fn, current, saved):
    if isinstance(saved[0], checkpoint.Packed):
        raw = current[0]
        fns = membership._loaded(raw.device)
        if fns is None:
            return False
        result = checkpoint.compare(fns, saved[0], raw)
        # Match g, beta and the original full-shaped cumsum independently.
        membership._launch(fn, len(raw), 256, *current, raw, *saved[1:], result[1:])
        return result.tolist() == [len(saved[0].side), 0]
    changed = current[0].new_zeros((1,), dtype=torch.int32)
    membership._launch(fn, current[0].size(0), 256, *current, *saved, changed)
    return not bool(changed.item())


def _part(data, state, cum, start, end):
    from . import prefill

    # Do not change the input shape of torch.cumsum. Each selected 64-row
    # tile is complete apart from the original prompt's padded final tile.
    sums = cum[:, :, start // 64 : (end + 63) // 64].contiguous()
    args = prefill._prepare(
        *(t[:, start:end] for t in data), state, cum=sums, strict=True
    )
    if args is None or not chunk_scan.eligible(*args):
        return None
    return chunk_scan.dispatch(*args)


class _Bank:
    def __init__(self, maximum, compact=False):
        self.compact = compact
        self.owner = get_ident()
        self.available = maximum
        self.exhausted = False
        self.entries = {}
        self.log = []
        self.closed = False
        self.stream = None

    def save(self, layer, inputs, pair):
        x, *rest = inputs
        out, state = pair
        if self.compact:
            fns = membership._loaded(x.device)
            if fns is None:
                return 0
            qkv = checkpoint.encode(fns, x, 56)
            values = checkpoint.encode(fns, out, 53)
        else:
            qkv = values = None
        # The original prefix output is already private. The packed QKV
        # input may instead be a view of the full convolution result.
        value = out if values is None else values
        sample = x if qkv is None else qkv
        cost = sample.nbytes + value.nbytes + state.nbytes + sum(t.nbytes for t in rest)
        if cost > self.available:
            return 0
        stored = (x.clone() if qkv is None else qkv, *(t.clone() for t in rest))
        entry = _Entry(stored, value, state)
        self.entries[layer] = entry
        self.available -= entry.nbytes
        return entry.nbytes

    def clear(self):
        self.closed = True
        self.entries.clear()
        self.stream = None

    def apply(self, layer, fn, x, data):
        from . import prefill

        if self.closed or self.owner != get_ident():
            raise RuntimeError("Expired DeltaNet bank or wrong thread")
        stream = torch.cuda.current_stream(x.device)
        if self.stream is None:
            self.stream = stream
        if self.stream != stream:
            raise RuntimeError("Keep DeltaNet checkpoints on their original stream")
        n = x.size(0)
        old = self.entries.get(layer)
        # Leave at least 256 tokens for the tail, even after a small deletion.
        p = (n - 320) // 64 * 64 if old is None else old.out.shape[1]
        size = 0 if old is None else old.nbytes

        def rejected(reason):
            self.log.append(Record(layer, n, 0, size, reason))

        if n < p + 256:
            return rejected("short")
        if old is None and (
            self.exhausted or self.available < _storage(p, self.compact)
        ):
            if self.compact:
                self.exhausted = True
            return rejected("budget")
        g, beta = data[-2:]
        cum = prefill._cumulative(g)
        inputs = x[:p], g[:, :p], beta[:, :p], cum[:, :, : p // 64].contiguous()
        if old is not None and not _matches(fn, inputs, old.inputs):
            return rejected("changed")
        if old is None:
            prefix = _part(data, None, cum, 0, p)
            if prefix is None:
                return rejected("backend")
        else:
            prefix = old.out, old.state
        tail = _part(data, prefix[1], cum, p, n)
        if tail is None:
            return rejected("backend")
        # Concatenation always returns fresh storage. Neither the raw views,
        # the checkpoint nor the saved output are exposed to the caller.
        if isinstance(prefix[0], checkpoint.Packed):
            fns = membership._loaded(x.device)
            if fns is None:
                return rejected("backend")
            values = tail[0].new_empty((1, n, 32, 128))
            checkpoint.restore(fns, prefix[0], values[:, :p])
            values[:, p:].copy_(tail[0])
        else:
            values = torch.cat((prefix[0], tail[0]), dim=1)
        result = values, tail[1]
        if old is None:
            cost = self.save(layer, inputs, prefix)
            if not cost:
                # The exception side buffer did not fit. Do not keep testing
                # the remaining layers against the same almost-full budget.
                self.exhausted = True
            self.log.append(Record(layer, n, 0, cost, "save" if cost else "capacity"))
        else:
            self.log.append(Record(layer, n, p, size, "hit"))
        return result


@contextmanager
def reuse_delta(*, max_bytes, compact=False):
    """Enable the ordered Rust scan and retain exact DeltaNet prefixes.

    Use on one thread and stream within a single trusted group of prompts.
    max_bytes limits retained tensor bytes. Scratch space for the current
    prompt and other layers is separate. Set compact=True to store the
    complete BF16 inputs and outputs as twelve bits with explicit exceptions.
    This does not alter the checkpoint precision. Unprofitable tensors are
    kept raw if they fit. All entries are released on exit.
    """
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("Set max_bytes to a nonnegative integer")
    if _active.get() is not None:
        raise RuntimeError("Do not nest DeltaNet banks")
    if type(compact) is not bool:
        raise TypeError("Pass a boolean to compact")
    bank = _Bank(max_bytes, compact)
    mark = _active.set(bank)
    try:
        with (
            chunk_scan.rust_scan()
            if chunk_scan._active.get() is None
            else nullcontext()
        ):
            yield bank.log
    finally:
        bank.clear()
        _active.reset(mark)


def run(layer, q, k, v, g, beta):
    bank = _active.get()
    if (
        bank is None
        or type(layer) is not int
        or not 0 <= layer < 40
        or layer % 4 == 3
        or (q.size(1) < 1024 and layer not in bank.entries)
        or g.data_ptr() % 4
        or beta.data_ptr() % 4
        or chunk_scan._active.get() is None
        or torch.cuda.is_current_stream_capturing()
        or torch.get_float32_matmul_precision() != "highest"
        or torch.are_deterministic_algorithms_enabled()
    ):
        return None
    x = _qkv(q, k, v)
    if (
        x is None
        or not qualified("rust_scan", q.device)
        or not qualified("delta_equal", q.device)
        or (bank.compact and not qualified("compact_delta", q.device))
    ):
        return None
    fns = membership._loaded(q.device)
    if fns is None:
        return None
    return bank.apply(layer, fns["delta_equal"], x, (q, k, v, g, beta))


def check(device, gen):
    fns = membership._loaded(device)
    if fns is None:
        return False
    fn = fns["delta_equal"]
    n = 128

    def random(cols, dtype):
        return torch.randn((n, cols), device=device, dtype=dtype, generator=gen)

    x = random(8192, torch.bfloat16)
    g = random(32, torch.float32)
    b = random(32, torch.bfloat16)
    g[0, 0] = 0.0
    c = random(32, torch.float32)
    data = x, g, b, c
    stored = tuple(t.clone() for t in data)
    if not _matches(fn, data, stored):
        return False
    for t, i, j in (
        (g, 0, 0),
        (b, 127, 31),
        (c, 28, 15),
        (x, 1, 0),
        (x, 63, 2048),
        (x, 127, 8191),
    ):
        raw = t.view(torch.int32 if t.dtype == torch.float32 else torch.int16)
        mask = -(2**31) if t is g else 1
        raw[i, j].bitwise_xor_(mask)
        if _matches(fn, data, stored):
            return False
        raw[i, j].bitwise_xor_(mask)
    return _matches(fn, data, stored)
