"""Weight-only H16 refinement. Keep the same width, tables and decoder.

The analytic and plain squared errors are both checked on the rounded BF16
reconstruction. A search proposal has no direct authority to alter a panel.
No activation trace, label or held-out prompt is an input to this module.
"""

from functools import cache

import torch

from . import parity, refine, trellis


@cache
def _tables(device):
    word = parity._book(device).int()
    j = torch.arange(32, device=device)
    signs = (1 - 2 * ((word[:, None] >> j[:16]) & 1)).float()
    flip = (
        1 - 2 * ((torch.tensor(refine.MASKS, device=device)[:, None] >> j) & 1)
    ).float()
    h = torch.tensor(
        [[1 - 2 * ((i & k).bit_count() & 1) for i in range(16)] for k in range(16)],
        device=device,
        dtype=torch.float32,
    )
    q = signs @ h
    # All dictionary values are integers exactly represented in BF16.
    pairs = torch.cat((q, q.square()), 1).T.contiguous().bfloat16()
    return signs, flip, h, pairs


def _levels(w, sl):
    # The stored pair table already accounts for the even-symbol rotation.
    lane = torch.arange(8, device=w.low.device, dtype=torch.int32)
    q = (w.low[sl].int()[..., None] >> (2 * lane)) & 3
    q |= ((w.high[sl].view(torch.uint8).int()[..., None] >> lane) & 1) << 2
    v = q.view(-1, 16, 4, 2)
    digit = v[..., 0] | (v[..., 1] << 3)
    prev = torch.roll(digit >> 2, 1, 1)
    return w.bias[(digit << 4) | prev].float().view(-1, 4, 32)


def _unpack(code):
    mode = (code[:, 2] >> 24) & 15
    amount = (code[:, 2] >> 28) & 15
    words = parity._unpack(code, "h16")
    j = torch.arange(32, device=code.device)
    signs = (1 - 2 * ((words[..., None] >> j) & 1)).float()
    return mode, amount, signs


def _basis(signs, mode, diag, h):
    # Two independent 16-point transforms. No approximation in these sums.
    a = signs[..., :16] @ h
    b = signs[..., 16:] @ h
    return torch.where(
        mode[:, None, None] == 0, signs, torch.cat((a + b, a - b), -1) * diag
    )


def _base(v, c, s):
    return (v * s[:, None, None] * c).bfloat16().float()


def _value(v, c, s, step, g, f):
    b = _base(v, c, s)
    delta = (step * s.abs() * g)[:, None, None] * f
    return torch.where(g[:, None, None] == 0, b, (b + delta).bfloat16().float())


def _errors(x, p, y):
    r = (y - x).square()
    return (r * p.square()).sum(-1), r.sum(-1)


def _both(a, b):
    return (a[0] < b[0]) & (a[1] <= b[1])


def _blend(p):
    w = p.square()
    energy = w.mean((-2, -1), keepdim=True)
    return (w + energy * 0.4) / (energy * 1.4).clamp_min(1e-30)


def _scales_reference(x, p, v, c, f, s, unit, g):
    """Check the final two BF16 roundings near a continuous least-squares fit."""

    def errors(scale, gain):
        y = _value(v, c, scale, unit, gain, f)
        return tuple(q.sum(-1) for q in _errors(x, p, y))

    best = errors(s, g)
    weight = _blend(p)
    scale, level = s, g
    for offset in (0, -1, 1):
        trial = (g + offset).clamp(1, 15)
        y = v * c + (s.sign() * unit * trial)[:, None, None] * f
        center = (x * y * weight).sum((-2, -1)) / (y.square() * weight).sum(
            (-2, -1)
        ).clamp_min(1e-28)
        center = torch.where((center * s > 0) & (center.abs() <= 65504), center, s)
        word = center.half().view(torch.int16)
        for gap in (0, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 8, -8, 12, -12, None):
            t = (word + gap).view(torch.float16).float() if gap is not None else s
            scores = errors(t, trial)
            win = _both(scores, best) & (t * s > 0) & t.isfinite() & (g > 0)
            best = (
                torch.where(win, scores[0], best[0]),
                torch.where(win, scores[1], best[1]),
            )
            scale = torch.where(win, t, scale)
            level = torch.where(win, trial, level)
    return scale, level


def _match_reference(rows, table):
    terms = table.float()
    # Use the same rounded BF16 inputs as the accelerated proposal. Rounding
    # of the FP32 dot products can affect close decisions across devices.
    return torch.cat(
        [
            (a.bfloat16().float() @ terms).argmin(1)
            for a in rows.reshape(-1, 32).split(512)
        ]
    )


def _coefficients(x, p, v, c, s, g, step, signs, diag, h, mode, second):
    """Linear and quadratic penalties for all legal signs in one half.

    For a Walsh panel and fixed half, each candidate contributes u to the
    left and +/-u to the right. Expand each weighted square and drop its
    constant. For identity panels u is a sign. The quadratic term is then
    constant, and H H^T = 16 I allows the same single 2048-word table.
    """
    start = 16 * second
    weight = _blend(p)
    z = (c * diag) * (step * s.abs() * g)[:, None, None]
    fixed = signs[..., 16 - start : 32 - start] @ h
    offset = torch.cat((fixed, fixed if second else -fixed), -1)
    target = x - _base(v, c, s)
    linear = -2 * z * (target - z * offset) * weight
    quad = z.square() * weight
    l = linear[..., :16] + (-1 if second else 1) * linear[..., 16:]
    q = quad[..., :16] + quad[..., 16:]
    same = (-2 * z * target * weight)[..., start : start + 16] @ (h / 16.0)
    identity = mode[:, None, None] == 0
    return torch.cat(
        (torch.where(identity, same, l), torch.where(identity, 0.0, q)), -1
    )


def _accept(x, p, before, after):
    # FP64 reduction over the actual payload, including BF16 rounding.
    # Break ties in favor of the existing file, and keep non-finite
    # candidates out. Extreme finite inputs may overflow intermediate FP32.
    def costs(y):
        diff = (x.double() - y.double()).view(-1, 128)
        return (diff * p.double().view(-1, 128)).square().sum(-1), diff.square().sum(-1)

    new = costs(after)
    return _both(new, costs(before)) & new[0].isfinite() & new[1].isfinite()


def _solve(x, p, v, c, s, code, search):
    sign_table, mask, h, lookup = _tables(x.device)
    if x.is_cuda:
        from .polish_gpu import match, scales
    else:
        scales, match = _scales_reference, _match_reference
    mode, g, signs = _unpack(code)
    diag = mask[mode.long(), None, :]
    unit = torch.where(mode == 0, 1 / 64, 1 / 512)
    f = _basis(signs, mode, diag, h) * c
    before = _value(v, c, s, unit, g, f)
    alt, level = scales(x, p, v, c, f, s, unit, g)
    improved = _accept(x, p, before, _value(v, c, alt, unit, level, f))
    s = torch.where(improved, alt, s)
    g = torch.where(improved, level, g)
    # Only the top nibble changes at this stage. Preserve all 88 sign bits.
    first = code.clone()
    first[:, 2] = (first[:, 2] & 0x0FFFFFFF) | (g << 28)
    if not search:
        return s.half(), first
    init = s
    before = _value(v, c, s, unit, g, f)
    for second in (0, 1):
        rows = _coefficients(x, p, v, c, s, g, unit, signs, diag, h, mode, second)
        ids = match(rows, lookup).view(-1, 4)
        proposed = signs.clone()
        proposed[..., second * 16 : second * 16 + 16] = sign_table[ids.long()]
        trial = _basis(proposed, mode, diag, h) * c
        existing = _value(v, c, s, unit, g, f)
        candidate = _value(v, c, s, unit, g, trial)
        keep = _both(_errors(x, p, candidate), _errors(x, p, existing))
        signs = torch.where(keep[..., None], proposed, signs)
        f = torch.where(keep[..., None], trial, f)
    s, g = scales(x, p, v, c, f, s, unit, g)
    new, _ = parity._pack(signs < 0, ((g << 4) | mode).byte(), "h16")
    after = _value(v, c, s, unit, g, f)
    ok = _accept(x, p, before, after)
    return torch.where(ok, s, init).half(), torch.where(ok[:, None], new, first)


def _validate(weight, prior, coded, search):
    if (
        type(coded) is not parity.Coded
        or coded.scheme != "h16"
        or coded.bits != 3
        or coded.fragment_words
        or type(search) is not bool
    ):
        raise ValueError("Use portable W3 H16 before fragment reordering")
    n, m, k = coded._check()
    dev = coded.low.device
    if dev.type not in ("cpu", "cuda") or (
        dev.type == "cuda" and not parity.checks.supported(dev)
    ):
        raise ValueError("Use CPU or the qualified GB10")
    refine._tensor(weight, (n, m, k), torch.bfloat16, dev, 2)
    refine._tensor(prior, (n, k), torch.float32, dev, 4)
    w = coded.base
    if not (
        bool((weight.abs() <= 64).all())
        and bool((prior.abs() <= 65536).all())
        and bool(((w.column > 0) & w.column.isfinite()).all())
        and bool(w.scale.isfinite().all())
        and bool(w.bias.isfinite().all())
    ):
        raise ValueError("Unexpected weight-only conversion inputs")
    return n, m, k


@torch.no_grad()
def polish_h16(weight, prior, coded, *, search=True):
    """Return a new portable H16 matrix, without modifying the original one.

    Accept only a strict reduction of the weighted FP64 sum of squared
    errors and no increase of the unweighted sum on the same 128 weights.
    Setting search=False only fits the scale and correction size.
    """
    n, m, _ = _validate(weight, prior, coded, search)
    w = coded.base
    dev = w.low.device
    out = parity.Coded.empty(trellis.Expert(w.shape, 3, 128, dev, cyclic=True), "h16")
    for name in ("low", "high", "column", "bias"):
        getattr(out.base, name).copy_(getattr(w, name))
    for i in range(n):
        data = weight[i].float().view(-1, 4, 32)
        p = prior[i].expand(m, -1).reshape_as(data)
        c = w.column[i].float().expand(m, -1).reshape_as(data)
        v = _levels(w, slice(i, i + 1))
        s = w.scale[i].float().flatten()
        code = coded.code[i].view(-1, 3)
        stride = 16384 if weight.is_cuda else 1024
        for start in range(0, len(s), stride):
            sl = slice(start, start + stride)
            values = _solve(data[sl], p[sl], v[sl], c[sl], s[sl], code[sl], search)
            out.base.scale[i].view(-1)[sl].copy_(values[0])
            out.code[i].view(-1, 3)[sl].copy_(values[1])
    return out
