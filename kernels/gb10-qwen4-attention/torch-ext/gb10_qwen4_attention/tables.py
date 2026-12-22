"""Exact BF16 pointwise functions, built once per device."""

from threading import Lock

import torch

_tables = {}
_lock = Lock()


@torch.inference_mode()
def _prepare(device):
    patterns = (
        torch.arange(65536, device=device, dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
    )
    result = (
        torch.nn.functional.silu(patterns),
        patterns.sigmoid(),
        2 * (patterns / 4).sigmoid(),
    )
    # Ensure that the persistent tensors are ready before another stream
    # can look them up. Never synchronize in the warm path.
    torch.cuda.current_stream(device).synchronize()
    return result


def lookup(device):
    if device not in _tables:
        if torch.cuda.is_current_stream_capturing():
            return None
        with _lock:
            if device not in _tables:
                _tables[device] = _prepare(device)
    return _tables[device]
