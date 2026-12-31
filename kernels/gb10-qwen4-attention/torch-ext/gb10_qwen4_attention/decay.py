"""Exhaustively validated lookup for the fixed Qwen4 decay factors."""

from functools import cache
from threading import Lock
from weakref import WeakKeyDictionary

import torch

from .runtime import supported, tensor

_entries = WeakKeyDictionary()
_lock = Lock()


@cache
def _codes(device):
    # Keep both signs, the central magnitude interval, and every NaN payload.
    # The constant tails are only a proposal. Verify every original bit pattern
    # against the full table for all heads in the actual layer before use.
    def arange(a, b):
        return torch.arange(a, b, device=device, dtype=torch.int32)

    keep = torch.cat([arange(0x2F00, 0x4801), arange(0x7F81, 0x8000)])
    both = torch.cat([keep, keep + 0x8000])
    bits = arange(0, 65536)
    mag = bits & 0x7FFF
    mapped = torch.where(
        mag > 0x7F80, mag - 0x7F80 + 0x1900, mag.clamp(0x2F00, 0x4800) - 0x2F00
    )
    indices = mapped + (bits >> 15) * keep.numel()
    return bits.short().view(torch.bfloat16)[:, None], both, indices


def _make(log, bias):
    a, keep, idx = _codes(log.device)
    g = -log.float().exp() * torch.nn.functional.softplus(a.float() + bias)
    expected = g.exp()
    table = expected.index_select(0, keep)
    if not torch.equal(
        expected.view(torch.int32), table.index_select(0, idx).view(torch.int32)
    ):
        return None
    return table, idx


def stamp(log, bias):
    return (
        id(log),
        log.data_ptr(),
        log._version,
        id(bias),
        bias.data_ptr(),
        bias._version,
    )


def coefficients(layer):
    log, bias = layer.A_log, layer.dt_bias
    if (
        not supported(log)
        or log.is_inference()
        or bias.is_inference()
        or not tensor(log, log.device, torch.bfloat16, (32,))
        or not tensor(bias, log.device, torch.bfloat16, (32,))
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    key = stamp(log, bias)
    with _lock:
        stored = _entries.get(layer)
        if stored is None or key != stored[0]:
            value = _make(log, bias)
            stored = _entries[layer] = (key, value)
        if stored[1] is None:
            return None
        return stored
