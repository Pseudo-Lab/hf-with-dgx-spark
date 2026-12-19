"""Convert subsets of Qwen4 W3 + H16 experts in the full model's geometry.

These functions run at conversion only. Use the original, unrounded BF16
checkpoint values and pass gate/up and down in matching expert order.
"""

import torch

from . import checks, moments, parity, trellis


def _rows(x):
    if not isinstance(x, torch.Tensor) or x.ndim != 3 or not 1 <= len(x) <= 256:
        raise ValueError("Expected one to 256 experts")
    n, m, k = x.shape
    if (
        (m, k) not in ((1024, 2048), (2048, 512))
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or x.is_neg()
        or x.data_ptr() % 16
        or not checks.supported(x.device)
    ):
        raise ValueError("Use contiguous original BF16 Qwen4 weights on GB10")
    return n, m, k


def _pad(x):
    pad = (-len(x)) % 8
    if not pad:
        return x
    # All reductions are private to an expert. Fill only the final
    # partial group, using real data that passed the input checks.
    return torch.cat((x, x[-1:].expand(pad, *x.shape[1:])))


@torch.no_grad()
def h16_priors(gate_up, gain):
    """Return the analytic weights for gate/up and down from one layer."""
    n, m, k = _rows(gate_up)
    if (m, k) != (1024, 2048) or (
        not isinstance(gain, torch.Tensor)
        or gain.device != gate_up.device
        or gain.shape != (8192,)
        or gain.dtype != torch.bfloat16
        or gain.is_neg()
        or not gain.is_contiguous()
        or not bool(gain.isfinite().all())
        or not bool(gate_up.abs().amax() <= 64)
    ):
        raise ValueError("Expected the original gate/up and 8192 MLP mixer gains")
    a = moments.incoming(gain)
    y = _pad(gate_up)
    b = moments.hidden(y, a[: len(y)])
    return a[:n].clone(), b[:n].clone()


def _trim(encoded, n):
    count, m, k = encoded._check()
    if not (
        type(n) is int
        and 1 <= n <= count
        and encoded.scheme == "h16"
        and not encoded.fragment_words
        and encoded.bits == 3
        and count % 8 == 0
    ):
        raise ValueError("Expected a complete eight-expert W3 H16 conversion")
    if n == count:
        return encoded
    raw = trellis.Expert((n, m, k), 3, 128, encoded.low.device, cyclic=True)
    out = parity.Coded.empty(raw, "h16")
    data = dict(encoded.named_buffers())
    for key, buf in out.named_buffers():
        src = data[key]
        # The FP16 pair book and empty tag are global, not per expert.
        if key not in ("base.bias", "tag"):
            src = src[:n]
        if src.shape != buf.shape or src.dtype != buf.dtype:
            raise ValueError("Changed H16 buffer layout")
        buf.copy_(src)
    out._check()
    return out


@torch.no_grad()
def pack_h16(weight, prior):
    """Create a portable cyclic W3 H16 matrix with whole-checkpoint grouping.

    Compute the two priors with h16_priors before discarding gate/up. For
    example, splitting a layer across workers must not change the shape of
    the reductions in _columns. The normal 256-expert path needs no padding.
    """
    n, _, k = _rows(weight)
    if (
        not isinstance(prior, torch.Tensor)
        or prior.device != weight.device
        or prior.shape != (n, k)
        or prior.dtype != torch.float32
        or not prior.is_contiguous()
        or prior.is_neg()
        or prior.data_ptr() % 16
        or not bool((prior.abs() <= 65536).all())
    ):
        raise ValueError("Use the matching contiguous FP32 channel weights")
    # Normalize the inputs to the eight-expert group used by trellis.pack.
    # This also keeps parity.encode's two-expert slices full.
    x, p = _pad(weight), _pad(prior)
    base = trellis.pack(
        x, 3, 128, p, signed_scales=True, cyclic=True, closed_search=True
    )
    return _trim(parity.encode(x, base, p, scheme="h16"), n)
