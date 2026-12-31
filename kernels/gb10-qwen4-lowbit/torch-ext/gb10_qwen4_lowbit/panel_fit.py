"""Optional fused W2/W3 expert scale fitting on the pinned GB10."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_CALLS = ContextVar("gb10_panel_fit_calls", default=None)
NAMES = ("panel_fit2", "panel_fit3", "panel_rank2", "panel_rank3")


@contextmanager
def rust_panel_fit(enabled=True):
    """Select scale fitting and ranking during expert conversion only.

    The group-64 and embedding paths stay on their existing solvers. Use
    rust_viterbi independently to change the path search. The counter
    records launches, including any qualification done inside the block.
    """
    if type(enabled) is not bool:
        raise TypeError("Pass a boolean to rust_panel_fit")
    calls = Counter()
    token = _CALLS.set(calls if enabled else None)
    try:
        yield calls
    finally:
        _CALLS.reset(token)


def _run(x, col, prior, group, book, bits, codes, cyclic, *, rank):
    """Accept only standard internal group-128 expert inputs after validation."""
    calls = _CALLS.get()
    if calls is None or group != 128 or col is None or x.dtype != torch.bfloat16:
        return None
    from . import checks, front, parity

    if (
        type(bits) is not int
        or bits not in (2, 3)
        or type(rank) is not bool
        or type(cyclic) is not bool
        or x.ndim != 3
        or not 0 < x.numel() < 2**31
        or x.size(2) % 128
        or not checks.supported(x.device)
    ):
        raise ValueError("Unexpected group-128 panel layout")

    n, m, k = x.shape
    count = x.numel() // 128
    lo, hi, scale = codes
    for t, shape, dtype in (
        (x, (n, m, k), torch.bfloat16),
        (col, (n, 1, k), torch.float32),
        (prior, (n, 1, k), torch.float32),
        (book, (16 << bits,), torch.float16),
        (scale, (count,), torch.float16),
        (lo, (count * 4, 4), torch.int16),
        (hi, (count * 4, 4) if bits == 3 else (0,), torch.uint8),
    ):
        if not (
            isinstance(t, torch.Tensor)
            and t.device == x.device
            and t.layout == torch.strided
            and t.shape == shape
            and t.dtype == dtype
            and t.is_contiguous()
            and not t.is_neg()
            and (
                not t.numel() or (t.data_ptr() and t.data_ptr() % t.element_size() == 0)
            )
        ):
            raise ValueError("Unexpected group-128 panel operand")

    error = scale.new_empty(count, dtype=torch.float32)
    outputs = (
        (error,) if rank else (torch.empty_like(scale), error, torch.empty_like(error))
    )
    mode = "rank" if rank else "fit"
    name = f"panel_{mode}{bits}"
    # One warp owns an entire FP32 reduction. No tail masks are needed.
    threads = min(256, (count & -count) * 32)
    layout = (int(cyclic) << 63) | ((m * k) << 32) | k
    front._launch(
        parity._functions(x.device)[name],
        count * 32 // threads,
        threads,
        x,
        col,
        prior,
        book,
        lo,
        hi if bits == 3 else lo,
        scale,
        *outputs,
        control=layout,
    )
    calls[name] += 1
    return error if rank else outputs
