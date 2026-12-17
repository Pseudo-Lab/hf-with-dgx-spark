"""FP32 rank-one factors for deferred Qwen4 verification on GB10."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from . import decay, membership
from .checks import qualified
from .runtime import supported, tensor

_plan = ContextVar("gb10_verify_window", default=None)


@contextmanager
def rust_window(enabled=True):
    """Select the CUDA Rust recurrence while constructing verification graphs.

    Counts launches during preparation and capture. A previously captured
    graph retains its choice, including after leaving this context. Short
    non-deferred windows and independent batches retain their original path.
    """
    if type(enabled) is not bool:
        raise TypeError("enabled must be bool")
    calls = Counter()
    token = _plan.set(calls if enabled else None)
    try:
        yield calls
    finally:
        _plan.reset(token)


def _launch(fns, x, ab, state, out, records, table, keys, sigmoid):
    n = len(x)
    width = 16 if n == 16 else 8
    name = f"verify{width}"
    membership._launch(
        fns[name],
        512 // width,
        32 * width,
        x,
        ab,
        state,
        out,
        records,
        table,
        keys,
        sigmoid,
        control=n,
    )
    return name


def advance(x, ab, state, out, records, coefficients, sigmoid):
    # Called only inside window.advance, after all private shapes have been
    # checked and after the fresh filtered, output and record allocations.
    calls = _plan.get()
    if calls is None or not (3 <= len(x) <= 8 or len(x) == 16):
        return False
    device = x.device
    table, keys = coefficients
    if not (
        supported(x)
        and x.data_ptr() % 8 == 0
        and tensor(table, device, torch.float32, (13056, 32))
        and tensor(keys, device, torch.int32, (65536,))
        and tensor(sigmoid, device, torch.bfloat16, (65536,))
        and keys is decay._codes(device)[2]
    ):
        return False
    fns = membership._loaded(device)
    if fns is None or not qualified("rust_window", device):
        return False
    name = _launch(fns, x, ab, state, out, records, table, keys, sigmoid)
    calls[name] += 1
    return True


def check(device, generator):
    from . import tables, window

    def bf(*shape):
        return torch.randn(
            shape, dtype=torch.bfloat16, device=device, generator=generator
        )

    fns = membership._loaded(device)
    coeff = decay._make(bf(32), bf(32))
    if fns is None or coeff is None:
        return False
    sigmoid = tables.lookup(device)[1]
    for n in (3, 8, 16):
        x, ab = bf(n, 1, 8192), bf(n, 2, 32)
        x[:, :, :128] = -0.0
        state = torch.randn((1, 32, 128, 128), device=device, generator=generator)
        out = x.new_empty(n, 32, 128)
        records = state.new_empty(n, 32, 260)
        expected, ref = torch.empty_like(out), torch.empty_like(records)
        window._advance[(256,)](
            x,
            ab,
            state,
            expected,
            ref,
            *coeff,
            sigmoid,
            16,
            n,
            True,
            num_warps=1,
            enable_fp_fusion=False,
        )
        _launch(fns, x, ab, state, out, records, *coeff, sigmoid)
        if not (
            torch.equal(out.view(torch.int16), expected.view(torch.int16))
            and torch.equal(
                records[:, :, :257].view(torch.int32), ref[:, :, :257].view(torch.int32)
            )
        ):
            return False
    return True
