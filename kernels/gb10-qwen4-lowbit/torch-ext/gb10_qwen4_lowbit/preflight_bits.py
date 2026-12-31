"""Byte comparisons for a private synthetic prefix on the current GB10 stream.

The GPU reads exactly the live rows, including both K/V heads at their
actual stride. It has no write access through the manifest. Do not expose
the temporary address table to a caller or accept one as input.
"""

import torch

from . import front, parity, refine


def _words(t, device):
    if (
        type(t) is not torch.Tensor
        or t.layout != torch.strided
        or t.device != device
        or t.dtype not in (torch.bfloat16, torch.float32, torch.int64)
        or not t.is_contiguous()
        or t.is_neg()
        or not 0 < t.nbytes < 2**35
        or t.nbytes % 8
        or t.data_ptr() % 8
        or not t.data_ptr()
    ):
        raise ValueError("Expected a nonempty aligned series of full 64-bit words")
    return t.nbytes // 8


def _binding(name, x):
    return (name, x.data_ptr(), x.dtype, x.device, x.shape, x.stride(), x.is_neg())


def _slices(name, live, ref):
    if live.shape != ref.shape or live.dtype != ref.dtype:
        raise ValueError("Incompatible cache snapshot")
    if live.is_contiguous():
        yield live, ref
    elif name in ("keys", "values") and live.ndim == 4 and live.shape[:2] == (1, 2):
        yield from zip(live.unbind(1), ref.unbind(1), strict=True)
    else:
        raise ValueError("Unexpected strided cache")


class _Prefix:
    """Retain this extent, both allocations and the descriptor until checked."""

    def __init__(self, runner, cache, *, defer=False):
        device = runner.device
        if device.type != "cuda" or torch.cuda.is_current_stream_capturing():
            raise ValueError("Require live CUDA outside capture")
        self.device = device
        self.stream = torch.cuda.current_stream()
        self.fn = parity._functions(device)["preflight_bits"]
        self.flag = torch.empty(1, dtype=torch.int32, device=device)
        self.length = runner.length
        if type(self.length) is not int or not 0 < self.length < 65536:
            raise ValueError("Invalid synthetic position")
        self.views = []
        self.bindings = []
        rows = []
        blocks = 0
        for name, x, _ in runner._views(cache):
            y = x.clone(memory_format=torch.contiguous_format)
            self.views.append((x, y))
            self.bindings.append(_binding(name, x))
            for a, b in _slices(name, x, y):
                words = _words(a, device)
                if _words(b, device) != words:
                    raise ValueError("Unexpected cache extent")
                rows.append((a.data_ptr(), b.data_ptr(), words, blocks))
                blocks += (words + 1023) // 1024
        if not 0 < len(rows) < 65536 or blocks >= 2**30:
            raise ValueError("Invalid private manifest size")
        self.blocks = blocks
        self.prefix = (len(rows) << 48) | (self.length << 32)
        self.defer = defer
        self.pending = 0
        if defer:
            # This private descriptor and every allocation it points to
            # outlive the last comparison on this stream. The Rust kernel
            # atomically ORs all faults into this prefix's single flag.
            self.host = torch.tensor(
                rows, dtype=torch.int64, device="cpu", pin_memory=True
            )
            self.table = self.host.to(device=device, non_blocking=True)
            self.flag.zero_()
        else:
            self.table = torch.tensor(rows, dtype=torch.int64, device=device)

    def check(self, runner, cache, actual, expected):
        if (
            self.stream != torch.cuda.current_stream()
            or self.device != runner.device
            or torch.cuda.is_current_stream_capturing()
            or runner.length != self.length
            or self.bindings != [_binding(k, x) for k, x, _ in runner._views(cache)]
        ):
            raise RuntimeError("Changed synthetic state binding or length")
        refine._tensor(runner.position, (1,), torch.int64, self.device, 8)
        # The captured head produces BF16. The final score processor converts
        # to FP32 only after selecting the last row on the generation path.
        if expected.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("Expected native BF16 or FP32 logits")
        refine._tensor(actual, expected.shape, expected.dtype, self.device, 8)
        refine._tensor(expected, expected.shape, expected.dtype, self.device, 8)
        words = _words(actual, self.device)
        if _words(expected, self.device) != words:
            raise ValueError("Changed logit extent")
        if not self.defer:
            self.flag.zero_()
        front._launch(
            self.fn,
            self.blocks + (words + 1023) // 1024,
            256,
            self.table,
            actual,
            expected,
            runner.position,
            self.flag,
            control=self.prefix | words,
        )
        self.pending += 1
        if not self.defer:
            self.finish()

    def finish(self):
        if (
            not self.pending
            or self.stream != torch.cuda.current_stream()
            or torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("Expected pending comparisons on the original stream")
        errors = self.flag.item()
        self.pending = 0
        if errors:
            raise RuntimeError(
                f"Block verification failed synthetic bits {errors} (position=1, logits=2, cache=4)"
            )


def _capture_restore(saved):
    """Only private copy_ operations. Trial retains all source and destination views."""
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.capture_begin()
        try:
            for _, dst, src in saved:
                dst.copy_(src)
        finally:
            graph.capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    return graph
