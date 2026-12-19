"""Refit the existing FP16 metadata of a closed W3 path, using weights only."""

import torch

from . import checks, refine, trellis


def _validate(weight, prior, original):
    n, m, k = refine._check_base(original)
    dev = original.low.device
    if original.bits != 3 or getattr(original, "rust_w3", False):
        raise ValueError("Use portable cyclic W3 before fragment reordering")
    if dev.type not in ("cpu", "cuda") or (
        dev.type == "cuda" and not checks.supported(dev)
    ):
        raise ValueError("Use CPU or the qualified GB10")
    refine._tensor(weight, (n, m, k), torch.bfloat16, dev, 2)
    refine._tensor(prior, (n, k), torch.float32, dev, 4)
    if not (
        bool((weight.abs() <= 64).all())
        and bool(((prior >= 1 / 16) & (prior <= 16)).all())
        and bool(((original.column > 0) & original.column.isfinite()).all())
        and bool(original.scale.isfinite().all())
        and bool(original.bias.isfinite().all())
    ):
        raise ValueError("Expected finite Qwen4 weights and channel gains")
    return n, m, k


def _addresses(w, sl):
    # Packed W3 rotates even symbols. Bits 2..5 of the previous pair
    # are the state at the start of the next pair, modulo 16 per path.
    lane = torch.arange(8, device=w.low.device, dtype=torch.int32)
    q = (w.low[sl].int()[..., None] >> (lane * 2)) & 3
    q |= ((w.high[sl].view(torch.uint8).int()[..., None] >> lane) & 1) << 2
    raw = q.view(-1, 16, 4, 2)
    pair = raw[..., 0] | (raw[..., 1] << 3)
    return ((pair << 4) | torch.roll(pair >> 2, 1, 1)).reshape(
        len(w.low[sl]), w.shape[1], -1
    )


def _fit_book(weight, prior, w, slices):
    # Floating atomics can move a centroid across the FP16 midpoint.
    # Each bounded fixed-point sum is independent of arrival order.
    acc = torch.zeros((2, w.bias.numel()), device=w.low.device, dtype=torch.float64)
    for sl in slices:
        idx = _addresses(w, sl)
        indices = (idx[..., None] << 1) + torch.arange(
            2, device=idx.device, dtype=torch.int32
        )
        indices = indices.reshape(-1).long()
        slope = (
            w.scale[sl].float()[..., None]
            * w.column[sl].float().view(len(idx), 1, -1, 128)
        ).flatten(-2)
        v = slope * prior[sl].square()[:, None, :]
        for dest, z in zip(acc, (v * weight[sl].float(), v * slope), strict=True):
            # < 2^31 terms in any projection. Each rounded term has
            # magnitude <= 2^30, so every partial sum fits in int64.
            step = z.abs().amax().clamp_min(2.0**-64) * (2.0**-30)
            val = (z.flatten() / step).round().long()
            sums = torch.zeros_like(dest, dtype=torch.int64)
            sums.scatter_add_(0, indices, val)
            dest.add_(sums.double() * step.double())
    before = w.bias.flatten()
    a, b = acc
    new = (a / b.clamp_min(1e-40)).half()
    use = (b > 0) & new.isfinite()
    w.bias.copy_(torch.where(use, new, before).view_as(w.bias))


def _values(levels, scale):
    return (levels.unflatten(-1, (-1, 128)) * scale[..., None]).flatten(-2)


def _decoded(levels, scale, col):
    return (_values(levels, scale) * col).bfloat16().float()


def _align_columns(x, levels, scale, col):
    # The same weight multiplies the loss of every entry in a column.
    gain = _values(levels, scale)

    def loss(c):
        return ((gain * c).bfloat16().float() - x).square().sum(1, keepdim=True)

    fit = (
        (
            (x * gain).sum(1, keepdim=True)
            / gain.square().sum(1, keepdim=True).clamp_min(1e-30)
        )
        .half()
        .float()
    )
    take = (fit > 0) & fit.isfinite() & (loss(fit) < loss(col))
    return torch.where(take, fit, col)


def _scale(x, p, levels, scale, col, search):
    def group(a):
        return a.unflatten(-1, (-1, 128)).sum(-1)

    def loss(s):
        return group((_decoded(levels, s, col) - x).square() * p)

    a = levels * col
    best = scale
    error = loss(best)
    # Try adjacent binary16 encodings. Include both signs without ever
    # stepping off the range of a nonzero magnitude or crossing zero.
    fit = (group(x * a * p) / group(a.square() * p).clamp_min(1e-30)).clamp(
        -65504, 65504
    )
    bits = fit.abs().half().view(torch.int16).int()
    offsets = (0, -1, 1, -2, 2, -4, 4, -7, 7, -12, 12, -18, 18) if search else (0,)
    for offset in offsets:
        raw = (bits + offset).clamp(0, 0x7BFF).short()
        s = raw.view(torch.float16).float().copysign(fit)
        trial = loss(s)
        take = trial < error
        best = torch.where(take, s, best)
        error = torch.where(take, trial, error)
    return best


def _improved(weight, prior, old, new, slices):
    # The entire pair book is shared across experts. If even one expert
    # regresses, reject the proposed matrix, including the book.
    changed = []
    safe = []
    for sl in slices:
        p = prior[sl, None, :].double()

        def score(w, sl=sl, p=p):
            diff = w.reference(sl.start, sl.stop).double() - weight[sl].double()
            return (diff * p).square().sum((1, 2)), diff.square().sum((1, 2))

        a, b = score(old)
        c, d = score(new)
        safe.append(((c <= a) & (d <= b)).all())
        changed.append((c < a).any())
    return bool(torch.stack(safe).all() & torch.stack(changed).any())


@torch.no_grad()
def refit_w3(weight, prior, original):
    """Return a separate portable cyclic W3 matrix with identical path bits.

    Fit all experts of one projection together. The FP16 pair table is
    shared, so fitting subsets gives a different model. No activation,
    label or prompt is used. Acceptance compares actual BF16 reconstructions
    by expert in FP64, with and without the supplied channel weights.
    """
    n, m, k = _validate(weight, prior, original)
    out = trellis.Expert(original.shape, 3, 128, original.low.device, cyclic=True)
    out.load_state_dict(original.state_dict())
    step = max(1, 2**23 // (m * k))
    slices = [slice(i, min(i + step, n)) for i in range(0, n, step)]
    for pass_id in range(2):
        _fit_book(weight, prior, out, slices)
        for sl in slices:
            x = weight[sl].float()
            p = prior[sl, None, :].square()
            levels = out.bias[_addresses(out, sl)].float().reshape_as(x)
            scale = out.scale[sl].float()
            col = _align_columns(x, levels, scale, out.column[sl, None, :].float())
            scale = _scale(x, p, levels, scale, col, pass_id == 1)
            out.scale[sl].copy_(scale)
            out.column[sl].copy_(col.squeeze(1))
    if not _improved(weight, prior, original, out, slices):
        out.load_state_dict(original.state_dict())
    return out
