"""Fit signed W3 n-gram rows with the same FP16 and BF16 roundings."""

import torch

from . import checks, front, parity, survivor, trellis

NAMES = (
    "trellis_first",
    "trellis_pos",
    "trellis_neg",
    "trellis_search",
)


def solve(x, initial, book):
    """Use only from Table.fill after the finite BF16 range check."""
    n = x.size(0)
    if not (
        0 < n <= 2**18
        and n % 2 == 0
        and x.shape == (n, 128)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and not x.is_neg()
        and checks.supported(x.device)
        and trellis._vector(initial, n, x.device)
        and initial.shape == (n,)
        and trellis._vector(book, 128, x.device)
        and book.shape == (128,)
    ):
        raise ValueError("Expected aligned signed W3 PLE rows on GB10")
    functions = parity._functions(x.device)
    launch = front._launch
    # All rows are independent. A short final shard can end on either
    # side of a normal block boundary, but never inside a warp.
    fit_threads = min(256, (n & -n) * 32)
    blocks = n * 32 // fit_threads

    def search(values, scale):
        result = survivor._try_encode(values, scale, book, 3, None, 128, False)
        if result is not None:
            return result
        low = torch.empty((n, 16), device=x.device, dtype=torch.int16)
        high = torch.empty_like(low, dtype=torch.uint8)
        threads = min(256, (n & -n) * 16)
        launch(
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
    upper = torch.empty_like(output, dtype=torch.uint8)
    scales = torch.empty_like(initial)
    best = torch.empty(n, device=x.device, dtype=torch.float32)
    fit = torch.empty_like(initial)
    error = torch.empty_like(best)
    power = torch.empty_like(best)
    for name, values in (("trellis_pos", x), ("trellis_neg", -x)):
        a, b = search(values, initial)
        launch(
            functions["trellis_first"],
            blocks,
            fit_threads,
            values,
            book,
            initial,
            a,
            b,
            fit,
            error,
            power,
        )
        c, d = search(values, fit)
        launch(
            functions[name],
            blocks,
            fit_threads,
            values,
            book,
            fit,
            c,
            d,
            a,
            b,
            error,
            power,
            output,
            upper,
            scales,
            best,
        )
    return output, upper, scales
