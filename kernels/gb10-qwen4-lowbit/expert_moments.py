"""Refit the W3 down projection on the Gaussian gate-up cross moments.

This offline experiment changes neither a trellis index nor the inference
operator. The bilinear gate approximation is an explicit modeling choice.
"""

import torch


def decode(weights):
    """Recover the actual BF16 values from four independent cyclic paths."""
    low, high, book = (weights[name] for name in ("low", "high", "bias"))
    m = low.shape[0]
    if (
        low.shape not in ((1024, 256), (2048, 64))
        or high.shape != (m, low.size(1) // 2)
        or low.dtype != torch.int16
        or high.dtype != torch.int16
        or book.shape != (1024, 2)
        or book.dtype != torch.float16
    ):
        raise ValueError("Expected one cyclic W3 expert")
    k = low.size(1) * 8
    if any(x.device != low.device for x in (high, book)):
        raise ValueError("Move the expert buffers together")
    j = torch.arange(8, device=low.device, dtype=torch.int32)
    symbols = ((low.int()[..., None] >> (2 * j)) & 3) | (
        ((high.contiguous().view(torch.uint8).int()[..., None] >> j) & 1) << 2
    )
    a, b = symbols.view(-1, 16, 4, 2).unbind(-1)
    cur = a | (b << 3)
    idx = (cur << 4) | (cur.roll(1, 1) >> 2)
    return book[idx].reshape(m, k).float()


def render(code, scale, column):
    m, k = code.shape
    if (
        code.dtype != torch.float32
        or scale.shape != (m, k // 128)
        or column.shape != (k,)
        or scale.dtype != torch.float16
        or column.dtype != torch.float16
    ):
        raise ValueError("Expected W3g128 scales and columns")
    return (
        (code.view(m, -1, 128) * scale.float()[:, :, None]).reshape(m, k)
        * column.float()
    ).bfloat16()


def cross(a, b, x, y):
    """E[h(a,b) h(x,y)^T] for h_i=(a_i z)(b_i z), z ~ N(0,I)."""
    u = (a * b).sum(-1, keepdim=True)
    v = (x * y).sum(-1, keepdim=True)
    return u * v.T + (a @ x.T) * (b @ y.T) + (a @ y.T) * (b @ x.T)


def prior(up, decoded, down, weights):
    if (
        up.shape != decoded.shape
        or up.ndim != 2
        or down.ndim != 2
        or up.size(0) != 2 * down.size(1)
        or weights.shape != (up.size(1),)
    ):
        raise ValueError("Mismatched gate/up pair or prior")
    a, b = (up.double() * weights.double()).chunk(2, 0)
    x, y = (decoded.double() * weights.double()).chunk(2, 0)
    d = down.double()
    energy = (d * (d @ cross(a, b, a, b))).sum(1)
    rhs = d @ cross(a, b, x, y)
    return energy, rhs, cross(x, y, x, y)


def energy(terms, values):
    ref, rhs, gram = terms
    v = values.double()
    dot = (v * rhs).sum(1)
    own = (v * (v @ gram)).sum(1)
    return ref, own, dot


def fit_row(terms, values, power=False):
    ref, own, dot = energy(terms, values)
    raw = (ref / own).sqrt() if power else dot / own
    return torch.where((own > 0) & (ref > 0), raw, 1.0).clamp(0.875, 1.125)[:, None]


def fit_blocks(terms, values, *, group=128):
    """Jointly solve for each output's four scales before FP16 rounding."""
    _, rhs, gram = terms
    m, h = values.shape
    if type(group) is not int or group < 1 or h % group or h < group:
        raise ValueError("Expected full blocks")
    n = h // group
    z = values.double().reshape(m, n, group)
    r = (z * rhs.reshape(m, n, group)).sum(-1)
    cols = []
    for i in range(n):
        prod = (z[:, i] @ gram[i * group : (i + 1) * group]).view_as(z)
        cols.append((prod * z).sum(-1))
    mat = torch.stack(cols, dim=-1)
    # A relative ridge pulls a singular or weak block toward unity.
    delta = (
        mat.diagonal(dim1=1, dim2=2).mean(-1, keepdim=True).clamp_min(1e-40) * 1.0e-6
    )
    mat.diagonal(dim1=1, dim2=2).add_(delta)
    return (
        torch.linalg.solve(mat, (r + delta).unsqueeze(-1))
        .squeeze(-1)
        .clamp(0.875, 1.125)
    )


def fit_columns(terms, values):
    """Optimize all hidden channels together, sharing one gain across outputs."""
    _, rhs, gram = terms
    z = values.double()
    r = (z * rhs).sum(0)
    mat = (z.T @ z) * gram
    delta = mat.diagonal().mean().clamp_min(1e-40) * 1.0e-6
    mat.diagonal().add_(delta)
    return torch.linalg.solve(mat, r + delta).clamp(0.875, 1.125)


def candidates(terms, code, s, c):
    """Each pair fits in the original two FP16 buffers. Never change indices."""
    v = render(code, s, c)
    yield "base", s, c, v

    def emit(name, gain, column):
        scale = (s * gain).half()
        y = render(code, scale, column)
        return name, scale, column, y

    yield emit("row", fit_row(terms, v), c)
    yield emit("power", fit_row(terms, v, True), c)
    yield emit("blocks", fit_blocks(terms, v), c)
    column = (c * fit_columns(terms, v)).half()
    z = render(code, s, column)
    yield "column", s, column, z
    pair = emit("joint", fit_blocks(terms, z), column)
    yield pair
    gain = fit_row(terms, pair[3], True)
    scaled = (pair[1] * gain).half()
    yield "joint_power", scaled, column, render(code, scaled, column)
