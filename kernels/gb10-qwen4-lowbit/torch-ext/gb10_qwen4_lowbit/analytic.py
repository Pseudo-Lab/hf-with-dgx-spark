"""Conversion-only, no activation samples. Keep the existing compact grid.

Given a Gaussian prior on normalized inputs and linearized SiLU, compute the
full cross moment between original and quantized expert intermediates. Move
down codes only if the rounded row has lower expected squared output error.
This improves a local surrogate. It does not guarantee better predictions.
"""

import torch


def moment(left, right):
    """E[u v^T] for pairs of bilinear features u_i = (a_i z)(b_i z)."""
    a, b = left.chunk(2, 1)
    c, d = right.chunk(2, 1)
    ac, ad = (a @ right.mT).chunk(2, -1)
    bc, bd = (b @ right.mT).chunk(2, -1)
    return (a * b).sum(-1, True) * (c * d).sum(-1)[:, None, :] + ac * bd + ad * bc


def grid(p, sl):
    """Recover the parameters of each fixed grid, including the column scales."""
    q = p.scale[sl].int()
    s = (q & 255).float() * p.bias[sl, :, 0, None].float()
    b = (q >> 8).float() * p.bias[sl, :, 1, None].float()
    return (
        s[..., None],
        b[..., None],
        p.column[sl, None].float().view(len(q), 1, -1, p.group),
    )


def project(target, s, b, c, bits):
    """Compare both bracketing BF16 reconstructions, including collapsed grids."""
    limit = (1 << bits) - 1
    t = target.unflatten(-1, (s.size(2), c.size(-1)))
    scaled = (t / c - b) / torch.where(s == 0, 1, s) + limit / 2
    lo = scaled.clamp(0, limit).floor()
    hi = (lo + 1).clamp(max=limit)

    def decode(u):
        return (((u - limit / 2) * s + b) * c).bfloat16().float()

    x, y = decode(lo), decode(hi)
    take = (t - y).abs() < (t - x).abs()
    return torch.where(take, hi, lo).int().flatten(-2), torch.where(take, y, x).flatten(
        -2
    )


def save(p, sl, q, changed):
    width = 4 if p.bits == 4 else 2
    lane = torch.arange(8, device=q.device, dtype=torch.int32)
    chunks = q.unflatten(-1, (-1, 8))
    small = (chunks & ((1 << width) - 1)) << (lane * width)
    words = small.sum(-1, dtype=torch.int32).to(p.low.dtype)
    p.low[sl].copy_(torch.where(changed, words, p.low[sl]))
    if p.bits == 3:
        high = (
            ((chunks >> 2) << lane).sum(-1, dtype=torch.int32).byte().view(torch.int16)
        )
        p.high[sl].copy_(torch.where(changed, high, p.high[sl]))


def improve(original, current, h, cross, params, bits, rounds=2):
    """Use the diagonal for a proposal and the complete quadratic to accept it."""
    strength = h.diagonal(dim1=-1, dim2=-2)[:, None, :].clamp_min(1.0e-30)
    gradient = current @ h - original @ cross
    output = torch.zeros_like(current, dtype=torch.int32)
    changed = torch.zeros_like(current[..., :1], dtype=torch.bool)
    change = torch.zeros_like(current[..., :1])
    for _ in range(rounds):
        # Damping discourages large moves when the Gaussian proxy is weak.
        codes, fitted = project(current - (0.8 * gradient) / strength, *params, bits)
        delta = fitted - current
        update = delta @ h
        cost = (delta * (update + 2 * gradient)).sum(-1, True)
        take = cost < 0
        current = torch.where(take, fitted, current)
        output = torch.where(take, codes, output)
        change += torch.where(take, cost, 0)
        gradient += torch.where(take, update, 0)
        changed |= take
    return output, changed, current, change


@torch.no_grad()
def refine(up, down, gate, packed, prior, *, stats=False, rounds=2):
    """Adjust compact down codes once during conversion. No extra runtime tensors."""
    n = up.size(0)
    if not (
        up.ndim == down.ndim == 3
        and up.shape == gate.shape
        and down.shape == packed.shape
        and up.size(1) == 2 * down.size(-1)
        and up.size(-1) == down.size(1)
        and packed.scale.dtype == torch.int16
        and type(rounds) is int
        and 1 <= rounds <= 4
        and up.size(0) == down.size(0)
        and not getattr(packed, "fragment_words", False)
        and prior.shape == (n, up.size(-1))
    ):
        raise ValueError("Expected a canonical compact pair of expert matrices")
    summary = []
    for start in range(0, n, 8):
        sl = slice(start, start + 8)
        b = up[sl].float() * prior[sl, None, :]
        q = gate.reference(start, start + 8).float() * prior[sl, None, :]
        h, cross = moment(q, q), moment(b, q)
        w = down[sl].float()
        original = packed.reference(start, start + 8).float()
        result, accepted, fitted, change = improve(
            w, original, h, cross, grid(packed, sl), packed.bits, rounds
        )
        save(packed, sl, result, accepted)
        if stats:
            if not torch.equal(fitted, packed.reference(start, start + 8).float()):
                raise RuntimeError("Non-canonical amended codes")
            ref = (w @ moment(b, b) * w).sum(-1)

            def loss(x, ref=ref, h=h, w=w, cross=cross):
                return ref + ((x @ h - 2 * (w @ cross)) * x).sum(-1)

            old, new = loss(original), loss(fitted)
            if not ((new - old <= 1e-5 * ref).all() and (change <= 0).all()):
                raise RuntimeError("Surrogate error increased")
            summary.append(
                torch.stack(
                    [
                        ref.mean(),
                        old.mean(),
                        new.mean(),
                        accepted.float().mean(),
                        (original != fitted).float().mean(),
                    ]
                )
            )
    if stats:
        return torch.stack(summary).mean(0).tolist()
