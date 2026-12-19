"""Opt into 16-state CUDA Rust conversion on a pinned GB10.

Only the Viterbi search changes. Scale fitting, final BF16 error evaluation,
the exact all-seed refinement, storage and decoding retain the old paths.
"""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_CALLS = ContextVar("gb10_survivor_calls", default=None)
THREADS = {
    "survivor_exp2": 256,
    "survivor_cyc2": 256,
    "survivor_ple2": 64,
    "survivor_exp3": 128,
    "survivor_cyc3": 256,
    "survivor_ple3": 256,
}
NAMES = tuple(THREADS)


@contextmanager
def rust_viterbi(enabled=True):
    """Try the register search for W2/W3 PLE and group-128 expert paths.

    The yielded counts are host launches, including any qualification during
    conversion. Keep existing group-64 and nonstandard input representations.
    No model state, device pointer or quantization statistics are retained.
    """
    if type(enabled) is not bool:
        raise TypeError("Pass a boolean to rust_viterbi")
    calls = Counter()
    token = _CALLS.set(calls if enabled else None)
    try:
        yield calls
    finally:
        _CALLS.reset(token)


def _try_encode(x, scale, book, bits, weights, group, cyclic):
    """Called only from validated encode() and the signed PLE fitter."""
    calls = _CALLS.get()
    if calls is None:
        return None
    from . import checks, front, parity, trellis

    table = weights is None
    if group != 128 or x.dtype != (torch.bfloat16 if table else torch.float32):
        return None
    n = x.size(0)
    key = f"survivor_{'ple' if table else 'cyc' if cyclic else 'exp'}{bits}"
    if key not in THREADS:
        return None
    if not (
        type(bits) is int
        and bits in (2, 3)
        and type(cyclic) is bool
        and not (cyclic and table)
        and n > 0
        and n % (2 if table else 4) == 0
        and x.shape == (n, 128 if table else 32)
        and x.numel() < 2**31
        and checks.supported(x.device)
        and x.layout == torch.strided
        and x.is_contiguous()
        and not x.is_neg()
        and trellis._vector(scale, n if table else n // 4, x.device)
        and trellis._vector(book, 16 << bits, x.device)
        and (
            table
            or (
                weights.device == x.device
                and weights.shape == x.shape
                and weights.dtype == torch.float32
                and weights.layout == torch.strided
                and weights.is_contiguous()
                and not weights.is_neg()
            )
        )
        and all(
            t.data_ptr() and not t.data_ptr() % t.element_size()
            for t in (x, scale, book, weights)
            if t is not None
        )
    ):
        raise ValueError("Expected aligned W2/W3 paths on the pinned GB10")
    threads = THREADS[key]
    # The last block may contain idle warps. Every live warp has two paths.
    low = x.new_empty((n, x.size(1) // 8), dtype=torch.int16)
    high = x.new_empty(low.shape if bits == 3 else (0,), dtype=torch.uint8)
    front._launch(
        parity._functions(x.device)[key],
        (n * 16 + threads - 1) // threads,
        threads,
        x,
        x if table else weights,
        scale,
        book,
        low,
        high if bits == 3 else low,
        control=n,
    )
    calls[key] += 1
    return low, high
