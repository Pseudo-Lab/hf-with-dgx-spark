"""Weight-only SiLU expert fits under an explicit Gaussian input model.

Use normalized probabilists' Hermite coefficients of the *scalar* gate.
All linear projections, derivatives and cross moments are CPU float64.
The runtime BF16 gate and expert launch path are deliberately unchanged.
"""

import math

import numpy as np
import torch

import expert_moments as fit


def incoming(gain):
    """Four independent normalized streams, constant input sigmoid 1/2."""
    if gain.dtype != torch.bfloat16 or gain.numel() != 8192:
        raise ValueError("Expected four normalized Qwen4 streams")
    return (gain.double().view(4, 2048) + 1).norm(dim=0) / 8


def coeff(sigma, degree=16, nodes=64):
    """Quadrature for E[SiLU(sigma U) He_j(U)] / sqrt(j!), U standard normal."""
    if (
        sigma.ndim != 1
        or sigma.device.type != "cpu"
        or sigma.dtype != torch.float64
        or not torch.isfinite(sigma).all()
        or (sigma < 0).any()
        or type(degree) is not int
        or not 2 <= degree <= 64
        or type(nodes) is not int
        or not degree < nodes <= 192
    ):
        raise ValueError("Invalid gate scales, degree or quadrature order")
    raw, w = np.polynomial.hermite_e.hermegauss(nodes)
    z = torch.from_numpy(raw)
    basis = [torch.ones_like(z), z]
    for j in range(1, degree):
        basis.append((z * basis[j] - math.sqrt(j) * basis[j - 1]) / math.sqrt(j + 1))
    v = torch.nn.functional.silu(z[:, None] * sigma)
    rows = (torch.stack(basis) * torch.from_numpy(w) / math.sqrt(2 * math.pi)) @ v
    # SiLU(x) - SiLU(-x) = x. Enforce the odd coefficients algebraically.
    rows[1] = sigma / 2
    rows[3::2] = 0
    return rows


def project(a, b, degree, nodes):
    """Represent (b z) SiLU(a z) as a linear form times a scalar polynomial."""
    if (
        a.ndim != 2
        or b.shape != a.shape
        or a.dtype != b.dtype
        or a.dtype != torch.float64
        or a.device != b.device
        or a.device.type != "cpu"
        or not torch.isfinite(b).all()
    ):
        raise ValueError("Expected two finite FP64 matrices")
    sigma = a.norm(dim=1)
    u = a / torch.where(sigma == 0, 1.0, sigma)[:, None]
    c = coeff(sigma, degree, nodes)
    return u, b, c


def cross(left, right):
    """E[(b z)(d z) f(u z)g(v z)] by two Gaussian integrations by parts.

    Hermite orthogonality supplies the power rho**j even at |rho| = 1.
    Products involving derivatives use the *same* truncated polynomials.
    No division by the angular distance or per-example calibration is needed.
    """
    u, b, c = left
    v, d, e = right
    if c.size(0) != e.size(0):
        raise ValueError("Use matching gate expansions")
    rho = (u @ v.T).clamp(-1, 1)
    bu = (b * u).sum(-1, keepdim=True)
    bv = b @ v.T
    du = u @ d.T
    dv = (d * v).sum(-1)
    same = b @ d.T
    left2 = bu * du
    right2 = bv * dv
    both = bu * dv + bv * du
    result = torch.zeros_like(rho)
    for j in range(c.size(0) - 1, -1, -1):
        result.mul_(rho)
        result.addcmul_(same, c[j, :, None] * e[j])
        if j + 1 < c.size(0):
            result.addcmul_(both, c[j + 1, :, None] * e[j + 1], value=j + 1)
        if j + 2 < c.size(0):
            w = math.sqrt((j + 1) * (j + 2))
            result.addcmul_(left2, c[j + 2, :, None] * e[j], value=w)
            result.addcmul_(right2, c[j, :, None] * e[j + 2], value=w)
    return result


def prior(up, decoded, down, weights, *, degree=16, nodes=64):
    if (
        up.ndim != 2
        or up.shape != decoded.shape
        or down.ndim != 2
        or up.size(0) != 2 * down.size(1)
        or weights.shape != (up.size(1),)
        or (weights < 0).any()
    ):
        raise ValueError("Mismatched gate, up, down or gains")
    a, b = (up.double() * weights.double()).chunk(2)
    x, y = (decoded.double() * weights.double()).chunk(2)
    left = project(a, b, degree, nodes)
    right = project(x, y, degree, nodes)
    d = down.double()
    reference = (d * (d @ cross(left, left))).sum(1)
    gram = cross(right, right)
    return reference, d @ cross(left, right), (gram + gram.T) / 2


def joint(terms, code, s, c, *, cycles=1):
    """Update only the existing column and block scales. Keep rounded winners."""
    if type(cycles) is not int or not 1 <= cycles <= 4:
        raise ValueError("Use one to four cycles")
    z = fit.render(code, s, c)

    def loss(y):
        ref, own, dot = fit.energy(terms, y)
        return (ref + own - 2 * dot).sum()

    best = loss(z)
    for _ in range(cycles):
        b = (c * fit.fit_columns(terms, z)).half()
        y = fit.render(code, s, b)
        a = (s * fit.fit_blocks(terms, y)).half()
        y = fit.render(code, a, b)
        cost = loss(y)
        if not torch.isfinite(cost):
            raise ValueError("Nonfinite fit")
        if cost >= best:
            break
        s, c, z, best = a, b, y, cost
    return s, c, z
