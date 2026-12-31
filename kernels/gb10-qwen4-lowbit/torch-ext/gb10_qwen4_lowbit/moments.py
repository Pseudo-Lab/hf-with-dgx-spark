"""Input-channel weights without a calibration set or synthetic activations.

Assume independent unit-normal streams before the four learned RMSNorm
gains. Approximate both sigmoids at zero. Global factors cancel on
normalization. Use the Gaussian fourth moment of the resulting bilinear
gate-up product to weight columns of the down projection. This is a proxy,
not a distributional guarantee. It only runs at checkpoint conversion.
"""

import torch


def _relative(s):
    scale = s.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-20)
    return (s / scale).clamp(1 / 16, 16)


def incoming(gain):
    if gain.numel() != 8192 or gain.dtype != torch.bfloat16:
        raise ValueError("Expected Qwen4 four-stream gains")
    factors = gain.float().view(4, 2048) + 1.0
    energy = factors.square().sum(0).sqrt()
    return _relative(energy).expand(256, -1).contiguous()


def product(a, b):
    """E[(a' z)^2 (b' z)^2], z ~ N(0,I)."""
    return a.square().sum(-1) * b.square().sum(-1) + 2 * (a * b).sum(-1).square()


def hidden(gate_up, prior):
    if (
        gate_up.ndim != 3
        or gate_up.shape[1:] != (1024, 2048)
        or prior.shape != (gate_up.size(0), 2048)
    ):
        raise ValueError("Unexpected projection or prior")
    weights = []
    for w, s in zip(gate_up.split(8), prior.split(8), strict=True):
        a, b = (w.float() * s[:, None, :]).chunk(2, dim=1)
        weights.append(_relative(product(a, b).sqrt()))
    return torch.cat(weights).contiguous()
