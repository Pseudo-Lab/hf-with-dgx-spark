"""Private rollback plan for linked, materialized 32K verification blocks.

All addresses originate in the captured target on this decoder's stream.
Every prefix is checked against scalar execution before this plan can serve
a request. No pointer table or destination may be passed to the public API.
"""

from bisect import bisect_left
from itertools import pairwise

import torch

from . import front, parity

B = torch.bfloat16
F = torch.float32
I = torch.int64
STATE = (1, 32, 128, 128)
STEPS = (16, 32, 260)
CONV = (1, 8192, 4)
TAIL = (1, 4, 256)
GROUP = (1, 8192, 128)
KEY = (1, 1, 128)
IDS = (1, 2)
PLE = (1, 8192, 9)
SIZES = {CONV: 30, TAIL: 10, GROUP: 10, IDS: 1, PLE: 1}


def _ptr(x, device, shape, dtype, align=16, *, strided=False):
    if (
        type(x) is not torch.Tensor
        or x.layout != torch.strided
        or x.shape != shape
        or x.device != device
        or x.dtype != dtype
        or x.is_neg()
        or not x.data_ptr()
        or x.data_ptr() % align
        or (x.stride() != (8192 * 25, 25, 1) if strided else not x.is_contiguous())
    ):
        raise ValueError("Invalid private linked snapshot layout")
    return x.data_ptr()


def _outputs(runner):
    """All cache destinations, including the two private lexical buffers."""
    yield runner.position, (1,), I, 8
    cache = runner.private
    for i in sorted(runner.coeff):
        yield cache.layers[i].cumulative_length_linear, (), I, 8
    for i in sorted(runner.coeff):
        yield cache.get_recurrent_state(i), STATE, F, 16
        yield cache.get_conv_state(i), CONV, B, 16
    for prefix in runner.prefixes.values():
        yield prefix.tail, TAIL, B, 16
        yield prefix.groups, GROUP, B, 16
    yield cache.get_conv_state(1, 2), IDS, I, 8
    yield cache.get_conv_state(1, 1), PLE, B, 16


def _bindings(runner):
    return tuple(
        _ptr(x, runner.device, shape, dtype, a)
        for x, shape, dtype, a in _outputs(runner)
    )


def _separate(spans):
    spans = sorted(spans)
    for (_, end), (start, _) in pairwise(spans):
        if start < end:
            raise ValueError("Overlapping live state")
    return [end for _, end in spans], [start for start, _ in spans]


def _ranges(runner):
    spans = []
    slots = {shape: set() for shape in (*SIZES, STATE)}
    for x, shape, dtype, alignment in _outputs(runner):
        start = _ptr(x, runner.device, shape, dtype, alignment)
        spans.append((start, start + x.nbytes))
        if shape in slots:
            slots[shape].add(start)
    if len(spans) != 113 or {k: len(v) for k, v in slots.items()} != SIZES | {
        STATE: 30
    }:
        raise ValueError("Unexpected linked destinations")
    return _separate(spans), slots


class _Plan:
    def __init__(self, block):
        r = block.runner
        self.width = w = block.width
        self.stream = r.stream
        self.device = dev = r.device
        if (
            dev.type != "cuda"
            or dev.index != torch.cuda.current_device()
            or self.stream != torch.cuda.current_stream()
            or torch.cuda.is_current_stream_capturing()
            or type(w) is not int
            or w not in (32, 64, 128, 256, 512, 1024)
            or block.stem
            or block.buffered
            or r.capacity != 32768
            or r.rust_striped_k
            or len(r.coeff) != 30
            or len(r.prefixes) != 10
            or len(block.pending) != 30
            or len(block.snapshots) != w - 1
        ):
            raise ValueError("Expected one private 32K linked target")
        self._held = (tuple(x for x, *_ in _outputs(r)), block.pending, block.snapshots)
        self._dest = _bindings(r)
        (ends, starts), slots = _ranges(r)

        def source(x, shape, dtype, align=16, *, strided=False):
            a = _ptr(x, dev, shape, dtype, align, strided=strided)
            end = a + (2 * (8191 * 25 + 9) if strided else x.nbytes)
            j = bisect_left(ends, a + 1)
            if j < len(ends) and end > starts[j]:
                raise ValueError("Linked snapshot aliases live cache")
            return a

        seen = set()
        states = [0] * (w // 16 * 30 * 3)
        for j, update in enumerate(block.pending):
            if len(update) != w // 8:
                raise ValueError("Expected a record per tile")
            dst = _ptr(update[0], dev, STATE, F)
            seen.add(dst)
            for h in range(w // 16):
                state = source(update[2 * h], STATE, F) if h else dst
                rec = source(update[2 * h + 1], STEPS, F)
                offset = (h * 30 + j) * 3
                states[offset : offset + 3] = [dst, state, rec]
        if seen != slots[STATE]:
            raise ValueError("Different recurrent destinations")
        undo = list(self._dest[:31])
        for entries in block.snapshots:
            row = {k: [] for k in SIZES}
            seen = set()
            for dst, src, *index in entries:
                k = tuple(dst.shape)
                if k not in row or len(index) != int(k == GROUP):
                    raise ValueError("Unexpected linked snapshot")
                dtype = I if k == IDS else B
                a = _ptr(dst, dev, k, dtype)
                if a not in slots[k] or a in seen:
                    raise ValueError("Different linked destinations")
                seen.add(a)
                b = source(
                    src,
                    KEY if k == GROUP else k,
                    dtype,
                    8 if k == IDS else 2 if k == PLE else 16,
                    strided=k == PLE,
                )
                row[k].extend((a, b))
                if index:
                    row[k].append(source(index[0], (1,), I, 8))
            if len(seen) != 52:
                raise ValueError("Incomplete linked snapshot")
            for k in (CONV, TAIL, GROUP, IDS, PLE):
                undo.extend(row[k])
        if len(undo) != 31 + (w - 1) * 114:
            raise ValueError("Incorrect rollback stride")
        self.fn = parity._functions(dev)["linked_commit"]
        with torch.no_grad(), torch.inference_mode(False):
            self._tables = tuple(
                torch.tensor(v, dtype=I, device=dev) for v in (states, undo)
            )
        self._sealed = self._seal()

    def _seal(self):
        return tuple(
            (id(t), t.data_ptr(), t.shape, t.stride(), t.dtype, t.device, t._version)
            for t in self._tables
        )

    def ready(self, runner):
        return self._seal() == self._sealed and self._dest == _bindings(runner)

    def commit(self, block, runner, n):
        if (
            block.runner is not runner
            or block.width != self.width
            or runner.device != self.device
            or self.stream != torch.cuda.current_stream()
            or torch.cuda.is_current_stream_capturing()
            or type(n) is not int
            or not 1 <= n <= self.width
            or self._seal() != self._sealed
        ):
            raise RuntimeError("Invalid linked commit or changed manifest")
        front._launch(
            self.fn,
            15360 + 1045 * (n < self.width),
            128,
            *self._tables,
            control=(self.width << 32) | n,
        )
