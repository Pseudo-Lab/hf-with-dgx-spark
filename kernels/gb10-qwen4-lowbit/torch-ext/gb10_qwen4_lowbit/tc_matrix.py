"""Decode 16-state trellis codewords. One lookup per pair for every prefill tile."""

import torch
import triton
import triton.language as tl

from . import fragments


@triton.jit
def _words(
    l, h, e, row, steps, valid, M: tl.constexpr, K: tl.constexpr, B: tl.constexpr
):
    base = (e * M + row)[:, None] * (K // 8) + steps[None, :]
    w = tl.load(l + base, mask=valid, other=0).to(tl.int32)
    lanes = tl.arange(0, 4)[None, None, :]
    pair = (w[:, :, None] >> (4 * lanes)) & 15
    if B == 3:
        upper = tl.load(h + base // 2, mask=valid, other=0).to(tl.int32)
        v = (upper >> ((base.to(tl.int32) % 2) * 8)) & 255
        z = (v[:, :, None] >> (2 * lanes)) & 3
        return (pair & 3) | ((pair & 12) << 1) | ((z & 1) << 2) | ((z & 2) << 4)
    return pair


@triton.jit
def _lane(a, b, c, j, B: tl.constexpr):
    if B == 3:
        source = tl.where(
            j < 5,
            a[:, :, None, :],
            tl.where(j < 10, b[:, :, None, :], c[:, :, None, :]),
        )
        end = ((a >> 30) & 3) | (((b >> 30) & 3) << 2) | (((c >> 30) & 3) << 4)
        return tl.where(j == 15, end[:, :, None, :], (source >> ((j % 5) * 6)) & 63)
    source = tl.where(j < 8, a[:, :, None, :], b[:, :, None, :])
    return (source >> (4 * (j % 8))) & 15


@triton.jit
def _point(
    W,
    H,
    T,
    e,
    row,
    tile,
    valid,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    FRAG: tl.constexpr,
    CYCLIC: tl.constexpr,
    VECTOR: tl.constexpr = False,
):
    if FRAG:
        J: tl.constexpr = max(1, N // 128)
        S: tl.constexpr = N // J
        r = e * M + row
        block = (
            (r[:, None] // 16) * (K // 128)
            + (tile * N) // 128
            + tl.arange(0, J)[None, :]
        )
        off = (r % 16)[:, None, None] * 4 + tl.arange(0, 4)[None, None, :]
        if VECTOR:
            # The first two columns in each vector belong to the two
            # eight-row halves. The last two contain the second plane.
            lane = off % 32
            ptr = block[:, :, None] * 128 + 4 * lane + off // 32
            a = tl.load(W + ptr, mask=valid, other=0)
            b = tl.load(W + ptr + 2, mask=valid, other=0)
            if B == 3:
                c = tl.load(
                    H + block[:, :, None] * 64 + 2 * lane + off // 32,
                    mask=valid,
                    other=0,
                )
            else:
                c = b
        else:
            ptr = block[:, :, None] * 128 + off
            a = tl.load(W + ptr, mask=valid, other=0)
            b = tl.load(W + ptr + 64, mask=valid, other=0)
            if B == 3:
                c = tl.load(H + block[:, :, None] * 64 + off, mask=valid, other=0)
            else:
                c = b
        j = tl.arange(0, S // 8)[None, None, :, None] + (tile * N % 128) // 8
        p = _lane(a, b, c, j, B)
        if CYCLIC:
            prev = _lane(a, b, c, (j + 15) % 16, B)
            idx = (p << 4) | (prev >> (2 * B - 4))
        else:
            prev = _lane(a, b, c, tl.maximum(0, j - 1), B)
            idx = (p << 4) | tl.where(j > 0, prev >> (2 * B - 4), 0)
    else:
        step = (tile * N) // 8 + tl.arange(0, N // 8)
        p = _words(W, H, e, row, step, valid, M, K, B)
        if CYCLIC:
            # Wrap separately inside every 128-column panel (four paths).
            back = tl.where(step % 16 == 0, step + 15, step - 1)
            prev = _words(W, H, e, row, back, valid, M, K, B)
            idx = (p << 4) | (prev >> (2 * B - 4))
        else:
            prev = _words(W, H, e, row, tl.maximum(0, step - 1), valid, M, K, B)
            idx = (p << 4) | tl.where(
                (step % 16 > 0)[None, :, None], prev >> (2 * B - 4), 0
            )
    data = tl.load(T + tl.reshape(idx, (R, N // 2)))
    a = (data & 65535).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    b = (data >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    return tl.reshape(tl.join(a, b), (R, N))


@triton.jit
def decode(
    W,
    H,
    S,
    Table,
    C,
    e,
    row,
    tile,
    valid,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    FRAG: tl.constexpr,
    CYCLIC: tl.constexpr,
    VECTOR: tl.constexpr = False,
):
    v = _point(W, H, Table, e, row, tile, valid, M, K, B, R, N, FRAG, CYCLIC, VECTOR)
    col = tile * N + tl.arange(0, N)
    J: tl.constexpr = max(1, N // G)
    groups = (
        (e * M + row)[:, None] * (K // G) + (tile * N) // G + tl.arange(0, J)[None, :]
    )
    scales = tl.load(S + groups, mask=valid, other=0.0).to(tl.float32)
    factors = tl.load(C + e * K + col, mask=valid, other=0.0).to(tl.float32)
    y = tl.reshape(tl.reshape(v, (R, J, N // J)) * scales[:, :, None], (R, N))
    return (y * factors[None, :]).to(tl.bfloat16)


def reference(w, start=0, end=None):
    n, m, k = w.shape
    start, end, _ = slice(start, end).indices(n)
    if start >= end:
        return torch.empty(0, m, k, device=w.low.device, dtype=torch.bfloat16)
    out = torch.empty(end - start, m, k, device=w.low.device, dtype=torch.bfloat16)
    for dst in out.split(4):
        sl = slice(start, start + len(dst))
        if getattr(w, "fragment_words", False):
            q = fragments.reference(w, sl.start, sl.stop)
        else:
            lane = torch.arange(8, device=w.low.device, dtype=torch.int32)
            q = (w.low[sl].int()[..., None] >> (2 * lane)) & 3
            if w.bits == 3:
                q = q | (
                    ((w.high[sl].view(torch.uint8).int()[..., None] >> lane) & 1) << 2
                )
        x = q.view(-1, 16, 4, 2)
        v = x[..., 0] | (x[..., 1] << w.bits)
        history = v >> (2 * w.bits - 4)
        old = (
            torch.roll(history, 1, 1)
            if w.cyclic
            else torch.nn.functional.pad(history[:, :-1], (0, 0, 1, 0))
        )
        scale = w.scale[sl].float()
        val = w.bias[(v << 4) | old].float().view(*scale.shape, -1)
        dst.copy_((val * scale[..., None]).flatten(-2) * w.column[sl, None, :].float())
        start += len(dst)
    return out
