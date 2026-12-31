"""One-time qualification for a 32-slot GB10 short-attention graph."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from . import checks, membership
from .runtime import supported, tensor

PV = (4, 64)
_CUTOFF = ContextVar("gb10_qsa_cutoff", default=None)


@contextmanager
def long_first(enabled=True):
    """Group long contexts first at capture, using the live lengths at replay."""
    if type(enabled) is not bool:
        raise ValueError("Use a boolean for QSA dispatch")
    token = _CUTOFF.set(512 if enabled else None)
    try:
        yield
    finally:
        _CUTOFF.reset(token)


def _run(q, k, v, positions, *, rust, inspect=False, cutoff=None):
    if cutoff is not None and (
        not rust or type(cutoff) is not int or cutoff not in (512, 2048)
    ):
        raise ValueError("Expected a supported Rust QSA threshold")
    from . import independent as group

    n, c = 32, 2048
    if not (
        supported(q)
        and tensor(q, q.device, torch.bfloat16, (n, 1, 16, 256))
        and all(tensor(x, q.device, torch.bfloat16, (n, 2, c, 256)) for x in (k, v))
        and tensor(positions, q.device, torch.int64, (n,))
        and all(t.data_ptr() % 16 == 0 for t in (q, k, v))
        and positions.data_ptr() % 8 == 0
    ):
        raise ValueError("Invalid private GB10 attention buffers")
    f = membership._loaded(q.device)
    if f is None:
        raise RuntimeError("Missing grouped attention functions")
    logits = q.new_empty((n, 16, c), dtype=torch.float32)
    prob = torch.empty_like(logits, dtype=q.dtype)
    alpha = logits.new_empty((n, 16))
    scale = logits.new_empty((n, 16, 16))
    y = torch.empty_like(q)
    if inspect:
        # The unused end of each slot must stay untouched.
        for a in (logits, prob, alpha, scale):
            a.fill_(5.8125)
        y.fill_(float("nan"))
    opt = {"num_warps": 1, "enable_fp_fusion": False}
    group._query[(128, 2, n)](q, k, logits, positions, c, **opt)
    group._normalize[(16, n)](logits, prob, alpha, scale, positions, c, **opt)
    if cutoff is not None:
        membership._launch(
            f["group_long_first"],
            *PV,
            prob,
            v,
            alpha,
            scale,
            y,
            positions,
            rows=n,
            planes=2,
            control=cutoff,
        )
    elif rust:
        membership._launch(
            f["group_value"], *PV, prob, v, alpha, scale, y, positions, rows=n, planes=2
        )
    else:
        group._value[(16, 2, n)](prob, v, alpha, scale, y, positions, c, **opt)
    return (logits, prob, alpha, scale, y) if inspect else y


def check(device, generator):
    def bf(*size):
        return torch.randn(
            size, device=device, dtype=torch.bfloat16, generator=generator
        )

    positions = torch.tensor(
        [
            0,
            1,
            2,
            7,
            8,
            15,
            16,
            17,
            31,
            32,
            33,
            63,
            64,
            126,
            127,
            128,
            129,
            161,
            213,
            254,
            255,
            256,
            511,
            512,
            643,
            832,
            1023,
            1024,
            1536,
            1919,
            2046,
            2047,
        ],
        device=device,
        dtype=torch.int64,
    )
    q = bf(32, 1, 16, 256)
    k, v = bf(32, 2, 2048, 256), bf(32, 2, 2048, 256)
    q[0].fill_(-0.0)
    q[2].mul_(2**-124)
    k[4].mul_(2**-125)
    v[6].mul_(2**-128)
    v[7].fill_(-0.0)
    k[3].mul_(10.0)
    q[3].mul_(15.0)
    dead = (
        torch.arange(2048, device=device)[None, None, :, None]
        > positions[:, None, None, None]
    )
    k.masked_fill_(dead, float("nan"))
    v.masked_fill_(dead, float("nan"))
    gold = _run(q, k, v, positions, rust=False, inspect=True)
    if not bool(torch.isfinite(gold[-1]).all().item()):
        return False
    for cutoff in (None, 512, 2048):
        trial = _run(q, k, v, positions, rust=True, inspect=True, cutoff=cutoff)
        if not all(
            torch.equal(x.view(torch.int16), y.view(torch.int16))
            for x, y in zip(gold, trial, strict=True)
        ):
            return False
    return True


def qualify(keys):
    if not supported(keys) or not checks.qualified("group_qsa", keys.device):
        raise RuntimeError("GB10 grouped attention failed its bitwise check")


def attend(q, k, v, positions):
    # The owner has already reserved the device positions and run the
    # one-time probe during construction, before graph capture.
    return _run(q, k, v, positions, rust=True, cutoff=_CUTOFF.get())
