"""An analytic top-k prior for experts under a one-direction Gaussian model.

Normalize the selected router direction. Approximate the other centered
scores by independent, identically distributed Gaussians with their RMS
standard deviation. No token, hidden-state sample or route trace enters
this prior. Empirical diagnostics live only in router_moments_run.
"""

import math

import torch


def geometry(router, weights, expert):
    if (
        router.ndim != 2
        or not 2 <= router.size(0) <= 256
        or weights.shape != (router.size(1),)
        or type(expert) is not int
        or not 0 <= expert < router.size(0)
        or not torch.isfinite(router).all()
        or not torch.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("Invalid expert or router")
    w = router.double() * weights.double()
    centered = w - w.mean(dim=0)
    lengths = centered.norm(dim=1)
    sd = lengths[expert]
    other = torch.cat((lengths[:expert], lengths[expert + 1 :])).square().mean().sqrt()
    if not (sd > 0 and other > 0):
        raise ValueError("Degenerate direction")
    return centered[expert] / sd, (sd / other).item()


def selection(ratio, *, experts=256, top=8, steps=4800):
    """P(selected), E[Z^2|selected] and E[Z^4|selected]. Z is standard normal."""
    if (
        type(ratio) not in (float, int)
        or not 0.25 <= ratio <= 4
        or type(experts) is not int
        or type(top) is not int
        or not 1 <= top <= experts <= 256
        or type(steps) is not int
        or not 2400 <= steps <= 96000
    ):
        raise ValueError("Expected a finite ratio, valid top-k and adequate quadrature")
    # Integrate over z directly to retain the far tail for smaller experts.
    d = 24.0 / steps
    coef = [math.comb(experts - 1, j) for j in range(top)]
    terms = []
    for i in range(steps):
        z = d * (i + 0.5) - 12.0
        a = ratio * z / math.sqrt(2)
        p = math.erfc(a) * 0.5
        q = math.erfc(-a) * 0.5
        keep = math.fsum(c * p**j * q ** (experts - 1 - j) for j, c in enumerate(coef))
        terms.append((z * z, keep * math.exp(-0.5 * z * z)))
    norm = math.fsum(w for _, w in terms)
    return (
        norm * d / math.sqrt(2 * math.pi),
        math.fsum(u * w for u, w in terms) / norm,
        math.fsum(u * u * w for u, w in terms) / norm,
    )


def cross(a, b, x, y, axis, m2, m4):
    """Exact fourth-order tensor contraction for the rank-conditioned surrogate.

    Three covariance products account for Gaussian pairings. Only the
    fourth cumulant along axis can be nonzero. Odd moments of the axis
    have zero partners among the independent centered Gaussian residuals.
    """
    if not (
        math.isfinite(m2)
        and math.isfinite(m4)
        and m2 > 0
        and m4 >= m2 * m2
        and axis.shape == (a.size(1),)
        and abs(axis.norm().item() - 1) < 1.0e-10
        and a.shape == b.shape
        and x.shape == y.shape
        and x.size(1) == a.size(1)
    ):
        raise ValueError("Invalid direction or conditional moments")
    u, v, s, t = (w @ axis for w in (a, b, x, y))
    r = m2 - 1
    ab = (a * b).sum(1) + r * u * v
    xy = (x * y).sum(1) + r * s * t
    ax = a @ x.T + r * torch.outer(u, s)
    by = b @ y.T + r * torch.outer(v, t)
    ay = a @ y.T + r * torch.outer(u, t)
    bx = b @ x.T + r * torch.outer(v, s)
    return (
        torch.outer(ab, xy)
        + ax * by
        + ay * bx
        + (m4 - 3 * m2 * m2) * torch.outer(u * v, s * t)
    )


def prior(up, decoded, down, weights, axis, m2, m4):
    if (
        up.ndim != 2
        or up.shape != decoded.shape
        or down.ndim != 2
        or up.size(0) != down.size(1) * 2
        or weights.shape != (up.size(1),)
    ):
        raise ValueError("Mismatched expert projections")
    a, b = (up.double() * weights.double()).chunk(2)
    x, y = (decoded.double() * weights.double()).chunk(2)
    source = cross(a, b, a, b, axis, m2, m4)
    gram = cross(x, y, x, y, axis, m2, m4)
    d = down.double()
    return (
        (d * (d @ source)).sum(1),
        d @ cross(a, b, x, y, axis, m2, m4),
        (gram + gram.T) * 0.5,
    )
