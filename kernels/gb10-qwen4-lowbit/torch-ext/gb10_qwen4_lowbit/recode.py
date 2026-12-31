"""Reopen the W3 trellis with the decoded H16 correction held fixed.

Four cyclic paths own disjoint sets of 32 weights per panel. Choose a
subset after examining both losses, then check the actual 128-value FP64
reductions. The converted representation uses the same decoder and storage.
"""

from functools import cache

import torch

from . import parity, polish, ring, trellis


@cache
def _subsets(device):
    # Row zero retains the original panel, including ties.
    return (
        (torch.arange(16, device=device)[:, None] >> torch.arange(4, device=device)) & 1
    ).bool()


def _cost(x, p, y):
    error = trellis._lanes(x.double() - y.double())
    return torch.stack(
        ((error * trellis._lanes(p.double())).square().sum(1), error.square().sum(1)), 1
    ).view(-1, 4, 2)


def _choose(x, p, before, after):
    # A single path can trade one error for the other. Consider all 16
    # sets and minimize the weighted cost subject to the plain constraint.
    diff = _cost(x, p, after) - _cost(x, p, before)
    mask = _subsets(x.device)
    total = torch.where(mask[None, :, :, None], diff[:, None], 0.0).sum(2)
    metric, plain = total.unbind(-1)
    valid = (plain <= 0) & metric.isfinite() & plain.isfinite()
    idx = torch.where(valid, metric, torch.inf).argmin(1)
    pick = mask[idx]
    selected = torch.where(
        pick.reshape(-1, 1), trellis._lanes(after), trellis._lanes(before)
    )
    keep = polish._accept(x, p, before, trellis._rows(selected).view_as(before))
    return keep[:, None] & pick


def _pack(symbols):
    physical = trellis._rotate(trellis._rows(symbols), 3).reshape(-1, 8)
    j = torch.arange(8, device=symbols.device, dtype=torch.int32)
    lo = ((physical & 3) << (j * 2)).sum(1, dtype=torch.int32).short()
    hi = ((physical >> 2) << j).sum(1, dtype=torch.int32).byte().view(torch.int16)
    return lo.view(-1, 16), hi.view(-1, 8)


def _proposal(x, p, c, s, code, levels, book, mode="mixed", residual=True):
    _, mask, h, _ = polish._tables(x.device)
    transform, g, signs = polish._unpack(code)
    basis = polish._basis(signs, transform, mask[transform.long(), None, :], h)
    step = torch.where(transform == 0, 1 / 64, 1 / 512)
    f = basis * c
    delta = (step * s.abs() * g)[:, None, None] * f
    prior = (
        polish._blend(p).sqrt()
        if mode == "mixed"
        else p
        if mode == "analytic"
        else torch.ones_like(p)
    )
    symbols = ring.encode(
        trellis._lanes(x),
        trellis._lanes(c),
        trellis._lanes(prior),
        s,
        book,
        3,
        correction=trellis._lanes(delta) if residual else None,
    ).int()
    proposed = trellis._rows(trellis._decode(symbols, book, 3, cyclic=True)).view_as(x)
    old = polish._value(levels, c, s, step, g, f)
    new = polish._value(proposed, c, s, step, g, f)
    take = _choose(x, p, old, new)
    # Store a W3 pair atomically. The most significant four bits of
    # the previous pair are part of the next pair's address.
    lo, hi = _pack(symbols)
    return take, lo, hi


@torch.no_grad()
def recode_h16(weight, prior, coded, *, mode="mixed", residual=True):
    """Return a fresh portable W3 H16 representation for one projection.

    Input contains the original BF16 weights, an analytic input prior and
    their portable H16 encoding. Use mode="mixed" to balance the normalized
    prior and an isotropic term. "analytic" and "plain" isolate each term.
    residual=False is a control which omits H16 only from the search.
    All variants verify both costs on the final decoded weights.
    """
    if (
        type(mode) is not str
        or mode not in ("mixed", "analytic", "plain")
        or type(residual) is not bool
    ):
        raise ValueError(
            "Expected mixed, analytic or plain scoring and a Boolean residual flag"
        )
    n, m, _ = polish._validate(weight, prior, coded, True)
    dev = coded.low.device
    if dev.type != "cuda":
        raise ValueError("The paired W3 search requires GB10")
    w = coded.base
    out = parity.Coded.empty(trellis.Expert(w.shape, 3, 128, dev, cyclic=True), "h16")
    if not torch.equal(w.bias.view(torch.int16), out.base.bias.view(torch.int16)):
        raise ValueError("The W3 pair dictionary must match the canonical codebook")
    out.base.column.copy_(w.column)
    out.base.scale.copy_(w.scale)
    out.code.copy_(coded.code)
    book = trellis._book(3, dev).float()
    for i in range(n):
        x = weight[i].view(-1, 4, 32)
        p = prior[i].expand(m, -1).reshape_as(x).contiguous()
        c = w.column[i].float().expand(m, -1).reshape_as(x)
        s = w.scale[i].float().flatten()
        levels = polish._levels(w, slice(i, i + 1))
        take, lo, hi = _proposal(
            x, p, c, s, coded.code[i].view(-1, 3), levels, book, mode, residual
        )
        # Each low word holds four rotated pairs and each high word
        # holds eight high bit pairs. Each group of four pairs uses all four paths.
        a = take.int()
        low_mask = (a[:, 0] | (a[:, 1] << 4) | (a[:, 2] << 8) | (a[:, 3] << 12)) * 15
        high_mask = (a[:, 0] | (a[:, 1] << 2) | (a[:, 2] << 4) | (a[:, 3] << 6)) * 3
        high_mask = high_mask | (high_mask << 8)
        for src, dst, values, masks in (
            (w.low[i], out.base.low[i], lo, low_mask),
            (w.high[i], out.base.high[i], hi, high_mask),
        ):
            bits = masks.short()[:, None]
            dst.view_as(values).copy_((src.view_as(values) & ~bits) | (values & bits))
    return out
