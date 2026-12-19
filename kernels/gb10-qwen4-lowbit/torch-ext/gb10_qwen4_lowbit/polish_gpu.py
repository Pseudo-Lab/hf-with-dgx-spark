"""Offline H16 proposal kernels. Rounded, per-panel checks decide what is kept."""

import torch
import triton
import triton.language as tl


@triton.jit
def _match(A, Book, Scores, Choices, BATCH: tl.constexpr, TILE: tl.constexpr):
    # Compare each 16-sign half with all 2048 extended Hamming words.
    # Never materialize the large score matrix. The book of Walsh values
    # and their squares consists entirely of exactly representable integers.
    group = tl.program_id(0)
    stripe = tl.program_id(1)
    i = group * BATCH + tl.arange(0, BATCH)
    j = stripe * TILE + tl.arange(0, TILE)
    k = tl.arange(0, 32)
    data = tl.load(A + i[:, None] * 32 + k[None, :]).to(tl.bfloat16)
    book = tl.load(Book + k[:, None] * 2048 + j[None, :])
    products = tl.dot(data, book, out_dtype=tl.float32)
    low, index = tl.min(
        products, 1, return_indices=True, return_indices_tie_break_left=True
    )
    address = i * (2048 // TILE) + stripe
    tl.store(Scores + address, low)
    tl.store(Choices + address, index + stripe * TILE)


def match(rows, book):
    batch, tile = 32, 128
    rows = rows.reshape(-1, 32).contiguous()
    if (
        not 0 < len(rows) < 2**25
        or len(rows) % batch
        or rows.dtype != torch.float32
        or book.shape != (32, 2048)
        or not book.is_contiguous()
        or book.dtype != torch.bfloat16
        or not rows.is_cuda
        or book.device != rows.device
        or book.is_neg()
        or rows.is_neg()
    ):
        raise ValueError("Invalid sign score table")
    scores = rows.new_empty((len(rows), 2048 // tile))
    choices = torch.empty_like(scores, dtype=torch.int32)
    _match[(len(rows) // batch, 2048 // tile)](
        rows, book, scores, choices, batch, tile, num_warps=4
    )
    return choices.gather(1, scores.argmin(1, keepdim=True)).flatten()


@triton.jit
def _scales(X, Weight, Source, Column, Basis, S, U, G, Output, Gain):
    i = tl.program_id(0)
    ix = i * 128 + tl.arange(0, 128)
    x = tl.load(X + ix)
    p = tl.load(Weight + ix)
    v = tl.load(Source + ix)
    c = tl.load(Column + ix)
    f = tl.load(Basis + ix)
    init = tl.load(S + i)
    unit = tl.load(U + i)
    g = tl.load(G + i)
    anchor = (v * init * c).to(tl.bfloat16).to(tl.float32)
    error = x - tl.where(
        g == 0,
        anchor,
        (anchor + (unit * tl.abs(init) * g) * f).to(tl.bfloat16).to(tl.float32),
    )
    w = p * p
    norm = tl.sum(w, 0) * (1.0 / 128.0)
    blended = (w + norm * 0.4) / tl.maximum(norm * 1.4, 1e-30)
    best = tl.sum(error * error * w, 0)
    plain = tl.sum(error * error, 0)
    scale = init
    gain = g
    polarity = tl.where(init < 0, -1.0, 1.0)
    # Evaluate the continuous optimum at the current and neighboring gain,
    # then check the actual two BF16 roundings for discrete FP16 candidates.
    for side in tl.range(0, 3, num_stages=1):
        level = tl.minimum(tl.maximum(g + tl.where(side == 0, 0, 2 * side - 3), 1), 15)
        y = v * c + (polarity * unit * level) * f
        a = tl.sum(x * y * blended, 0) / tl.maximum(tl.sum(y * y * blended, 0), 1e-28)
        center = tl.where((a * init > 0) & (tl.abs(a) <= 65504.0), a, init)
        word = center.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.int32)
        for j in tl.range(0, 16, num_stages=1):
            d = (j + 1) // 2
            gap = tl.where(d <= 4, d, tl.where(d == 5, 6, tl.where(d == 6, 8, 12)))
            shift = tl.where(j % 2 == 1, gap, -gap)
            step = (
                (word + shift).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            )
            step = tl.where(j == 15, init, step)
            a0 = (v * step * c).to(tl.bfloat16).to(tl.float32)
            a1 = (a0 + (unit * tl.abs(step) * level) * f).to(tl.bfloat16).to(tl.float32)
            sq = (x - a1) * (x - a1)
            ew = tl.sum(sq * w, 0)
            es = tl.sum(sq, 0)
            valid = (step * init > 0) & (tl.abs(step) <= 65504.0) & (g > 0)
            commit = valid & (ew < best) & (es <= plain)
            best = tl.where(commit, ew, best)
            plain = tl.where(commit, es, plain)
            scale = tl.where(commit, step, scale)
            gain = tl.where(commit, level, gain)
    tl.store(Output + i, scale)
    tl.store(Gain + i, gain)


def scales(x, p, v, c, f, s, unit, g):
    vectors = [t.contiguous() for t in (x, p, v, c, f)]
    if not (
        s.is_cuda
        and s.ndim == 1
        and 0 < len(s) < 2**24
        and all(
            t.device == s.device
            and t.dtype == torch.float32
            and t.shape == (len(s), 4, 32)
            and not t.is_neg()
            for t in vectors
        )
        and g.dtype == torch.int32
        and s.dtype == unit.dtype == torch.float32
        and all(
            t.shape == s.shape
            and t.device == s.device
            and t.is_contiguous()
            and not t.is_neg()
            for t in (s, unit, g)
        )
    ):
        raise ValueError("Invalid scale selection inputs")
    output = torch.empty_like(s)
    gain = torch.empty_like(g)
    _scales[(len(s),)](
        *vectors, s, unit, g, output, gain, num_warps=1, enable_fp_fusion=False
    )
    return output, gain
