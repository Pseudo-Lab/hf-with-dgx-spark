"""Fit W2/W3 n-gram rows with the same FP16 and BF16 roundings."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache

import torch

from . import checks, front, parity, survivor, trellis

_CALLS = ContextVar("gb10_ple_fit_calls", default=None)
NAMES = (
    "trellis2_first",
    "trellis2_pos",
    "trellis2_neg",
    "trellis_first",
    "trellis_pos",
    "trellis_neg",
    "trellis_search",
)


@contextmanager
def rust_ple_fit(enabled=True):
    """Also use CUDA Rust scale selection for W2 and unsigned W3 PLE.

    Search is controlled separately by rust_viterbi(). Count host launches
    of the fitting kernels, including calls from Table qualification. The
    existing signed W3 default and rust_table=False are unchanged.
    """
    if type(enabled) is not bool:
        raise TypeError("Pass a boolean to rust_ple_fit")
    calls = Counter()
    token = _CALLS.set(calls if enabled else None)
    try:
        yield calls
    finally:
        _CALLS.reset(token)


def active():
    return _CALLS.get() is not None


@cache
def qualify(device, bits, signed_scales):
    """Once per new fit and device, independently of the Viterbi override."""
    g = torch.Generator(device=device).manual_seed(2071)
    x = torch.randn(130, 128, dtype=torch.bfloat16, device=device, generator=g)
    x[0].zero_()
    x[1].fill_(-0.0)
    initial = x.float().square().mean(1).sqrt().half()
    book = trellis._book(bits, device)
    with survivor.rust_viterbi(False), rust_ple_fit(False):
        ref = trellis._choose(
            x, None, None, 128, initial, book, bits, signed_scales=signed_scales
        )
        test = solve(x, initial, book, bits=bits, signed_scales=signed_scales)
    for a, b in zip(test, ref, strict=True):
        if (
            a.shape != b.shape
            or a.dtype != b.dtype
            or not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        ):
            raise RuntimeError("PLE fit changed packed codes or scales")
    return True


def solve(x, initial, book, *, bits=3, signed_scales=True):
    """Use only from Table.fill after the finite BF16 range check."""
    if x.ndim != 2:
        raise ValueError("Expected a W2/W3 matrix")
    n = x.size(0)
    if not (
        type(bits) is int
        and bits in (2, 3)
        and type(signed_scales) is bool
        and 0 < n <= 2**18
        and n % 2 == 0
        and x.shape == (n, 128)
        and x.dtype == torch.bfloat16
        and x.layout == torch.strided
        and x.is_contiguous()
        and not x.is_neg()
        and checks.supported(x.device)
        and trellis._vector(initial, n, x.device)
        and initial.shape == (n,)
        and trellis._vector(book, 16 << bits, x.device)
        and book.shape == (16 << bits,)
        and all(
            t.layout == torch.strided and t.data_ptr() and not t.data_ptr() % 2
            for t in (x, initial, book)
        )
    ):
        raise ValueError("Expected aligned W2/W3 PLE rows on GB10")
    functions = parity._functions(x.device)
    names = "trellis2" if bits == 2 else "trellis"
    calls = _CALLS.get()

    def fit_kernel(suffix, *args):
        name = names + suffix
        front._launch(functions[name], blocks, fit_threads, *args)
        if calls is not None:
            calls[name] += 1

    # All rows are independent. A short final shard can end on either
    # side of a normal block boundary, but never inside a warp.
    fit_threads = min(256, (n & -n) * 32)
    blocks = n * 32 // fit_threads

    def search(values, scale):
        if bits == 2:
            return trellis.encode(values, scale, book, 2)
        result = survivor._try_encode(values, scale, book, 3, None, 128, False)
        if result is not None:
            return result
        low = torch.empty((n, 16), device=x.device, dtype=torch.int16)
        high = torch.empty_like(low, dtype=torch.uint8)
        threads = min(256, (n & -n) * 16)
        front._launch(
            functions["trellis_search"],
            n * 16 // threads,
            threads,
            values,
            book,
            scale,
            low,
            high,
        )
        return low, high

    output = torch.empty((n, 16), device=x.device, dtype=torch.int16)
    upper = x.new_empty(output.shape if bits == 3 else (0,), dtype=torch.uint8)
    scales = torch.empty_like(initial)
    best = torch.empty(n, device=x.device, dtype=torch.float32)
    fit = torch.empty_like(initial)
    error = torch.empty_like(best)
    power = torch.empty_like(best)

    def codes(low, high):
        return (low, high) if bits == 3 else (low,)

    for negative in range(1 + int(signed_scales)):
        values = -x if negative else x
        a, b = search(values, initial)
        fit_kernel("_first", values, book, initial, *codes(a, b), fit, error, power)
        c, d = search(values, fit)
        fit_kernel(
            "_neg" if negative else "_pos",
            values,
            book,
            fit,
            *codes(c, d),
            *codes(a, b),
            error,
            power,
            *codes(output, upper),
            scales,
            best,
        )
    return output, upper, scales
