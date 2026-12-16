"""Compute channelwise distortions offline from projection weights only."""

import torch


def dot(a, b):
    return (a * b).sum(-1)


def moments(a, b, x, y):
    """Uncentered E[(a.z)(b.z)(x.z)(y.z)] for independent standard normals."""
    return dot(a, b) * dot(x, y) + dot(a, x) * dot(b, y) + dot(a, y) * dot(b, x)


def power(a, b):
    return dot(a, a) * dot(b, b) + 2 * dot(a, b).square()


def distortions(up, down, prior):
    """Score W3 and H16 decisions after multiplying by the down columns.

    Shapes are [expert, 2*hidden, input], [expert, output, hidden] and
    [expert, input]. The order of each triple is original, bare, corrected.
    Linearize the gate activation at zero. Its slope cancels in the ratio.
    Sum hidden channels separately, dropping inter-channel cross terms.
    """
    if len(up) != 3 or len(down) != 3 or prior.ndim != 2:
        raise ValueError("Expected three versions of each projection and a prior")
    n, k = prior.shape
    h = up[0].size(1) // 2
    if any(w.shape != (n, 2 * h, k) for w in up) or any(
        w.shape != (n, down[0].size(1), h) for w in down
    ):
        raise ValueError("Expert or channel mismatch")
    p = prior.double()[:, None, :]

    def inputs(w):
        return (w.double() * p).chunk(2, 1)

    def outputs(w):
        return w.double().transpose(1, 2).contiguous()

    a, b = inputs(up[0])
    d = outputs(down[0])
    dd = dot(d, d)
    original = (dd * power(a, b)).sum(1)
    # Use the same channel pairing for both down choices.
    pairs = []
    for w in down[1:]:
        e = outputs(w)
        pairs.append((dot(e, e), dot(d, e)))
    scores = []
    for w in up[1:]:
        x, y = inputs(w)
        cross, own = moments(a, b, x, y), power(x, y)
        for ee, de in pairs:
            err = original + (ee * own - 2 * de * cross).sum(1)
            scores.append(err / original)
    return torch.stack(scores, 1)


def integers(values, scale):
    # Reject degenerate experts and overflows before converting to integers.
    valid = torch.isfinite(values) & (values >= -1e-12) & (values < (2**62) / scale)
    if not bool(valid.all()):
        raise ValueError("Invalid relative distortion")
    return (values.clamp_min(0) * scale).round().long().tolist()
