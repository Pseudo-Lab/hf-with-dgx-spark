"""Small GB10 projections with explicit summation order for one Qwen4 stream."""

import torch
import triton
import triton.language as tl

from .kernels import _halves, _serial


@triton.jit
def _inject(X, Y, F, Out, CH: tl.constexpr):
    c = tl.program_id(0)
    p = c * CH + tl.arange(0, CH)
    pos = p % 2048 + (p // 8192) * 2048
    w = tl.load(F + c // (2048 // CH)).to(tl.float32)
    h = tl.load(X + p).to(tl.float32)
    y = tl.load(Y + pos).to(tl.float32)
    tl.store(Out + p, h + (w * y).to(tl.bfloat16).to(tl.float32))


def join(x, y, f):
    r = torch.empty_like(x)
    _inject[(x.numel() // 128,)](x, y, f, r, 128, num_warps=1, enable_fp_fusion=False)
    return r


@triton.jit
def _ab(X, A, B, P, R: tl.constexpr, U: tl.constexpr, D: tl.constexpr):
    gid = tl.program_id(0)
    a = gid * R + tl.arange(0, R)
    if gid < 32 // R:
        w = A
    else:
        w = B
    row = a % 32
    init = tl.full((R, 32), 0.0, tl.float32)
    acc = ()
    for j in tl.static_range(D):
        acc += (init,)
    for step in range(8 // U):
        for j in tl.static_range(U):
            k = (step * U + j) * 256 + tl.arange(0, 256)
            mat = tl.load(w + row[:, None] * 2048 + k[None, :]).to(tl.float32)
            tmp = ()
            for t in tl.static_range(D):
                x = tl.load(X + k + t * 2048).to(tl.float32)
                tmp += (
                    _serial(
                        tl.permute(tl.reshape(mat * x[None, :], (R, 8, 32)), (0, 2, 1)),
                        acc[t],
                    ),
                )
            acc = tmp
    for t in tl.static_range(D):
        s = _halves(_halves(acc[t], R, 16), R, 8)
        r = _halves(_halves(_halves(s, R, 4), R, 2), R, 1)
        tl.store(P + a + t * 64, tl.reshape(r, (R,)))


def coefficients(layer, x):
    n = x.size(0)
    y = x.new_empty((n, 2, 32))
    _ab[(64,)](
        x,
        layer.in_proj_a.weight,
        layer.in_proj_b.weight,
        y,
        1,
        2 if n == 1 else 1,
        n,
        num_warps=1,
        num_stages=2,
    )
    return y


# cuBLAS splits a 2048-channel scalar product into 227 nine-value
# groups and a final five-value group. Keep the exact butterfly in each
# group and left fold 228 FP32 partials. The order matters on cancellation.
@triton.jit
def _slice(X, W, r, column: tl.constexpr):
    pos = r * 9 + column
    x = tl.load(X + pos, mask=pos < 2048, other=0.0).to(tl.float32)
    w = tl.load(W + pos, mask=pos < 2048, other=0.0).to(tl.float32)
    return x * w


@triton.jit
def _part(X, W, r):
    return (
        ((_slice(X, W, r, 0) + _slice(X, W, r, 8)) + _slice(X, W, r, 4))
        + (_slice(X, W, r, 2) + _slice(X, W, r, 6))
    ) + (
        (_slice(X, W, r, 1) + _slice(X, W, r, 5))
        + (_slice(X, W, r, 3) + _slice(X, W, r, 7))
    )


@triton.jit
def _warp(X, W, Out):
    slot = tl.program_id(0)
    X = X + slot * 2048
    lanes = tl.arange(0, 32)
    s = tl.full((32,), 0.0, tl.float32)
    for i in tl.static_range(8):
        a = _part(X, W, lanes + i * 32)
        for j in tl.static_range(4 if i == 7 else 32):
            s += tl.gather(a, lanes * 0 + j, axis=0)
    tl.store(Out + slot + lanes, s, mask=lanes == 0)


def shared(x, w):
    result = x.new_empty((x.size(0), 1))
    _warp[(x.size(0),)](x, w, result, num_warps=1, enable_fp_fusion=False)
    return result


# For the four output channels of the injection projection, 29 groups
# of 256 take the first 7424 terms. The last 768 feed the first three
# groups before the even/odd and warp reductions.
@triton.jit
def _dot(X, W, r, k, valid):
    w = tl.load(W + r * 8192 + k, mask=valid, other=0).to(tl.float32)
    x = tl.load(X + k, mask=valid, other=0).to(tl.float32)
    return w * x


@triton.jit
def _blocks(X, W, Raw):
    slot = tl.program_id(1)
    pid = tl.program_id(0)
    X = X + slot * 8192
    Raw = Raw + slot * 116
    g = pid // 4
    r = pid % 4
    k = g * 256 + tl.arange(0, 256)
    y = _dot(X, W, r, k, True) + _dot(X, W, r, k + 7424, g < 3)
    lo, hi = tl.split(tl.reshape(y, (1, 128, 2)))
    a = _halves(lo + hi, 1, 64)
    b = _halves(_halves(a, 1, 32), 1, 16)
    c = _halves(_halves(b, 1, 8), 1, 4)
    d = _halves(_halves(c, 1, 2), 1, 1)
    tl.store(Raw + pid, tl.sum(tl.reshape(d, (1,)), 0))


@triton.jit
def _end(Raw, Output):
    slot = tl.program_id(0)
    Raw = Raw + slot * 116
    Output = Output + slot * 4
    i = tl.arange(0, 16)
    value = tl.load(Raw + i)
    for n in tl.static_range(1, 8):
        value += tl.load(Raw + n * 16 + i, mask=n * 16 + i < 116, other=0)
    a, b = tl.split(tl.permute(tl.reshape(value, (2, 2, 4)), (2, 1, 0)))
    s, t = tl.split(a)
    u, v = tl.split(b)
    tl.store(Output + tl.arange(0, 4), ((s + t) + u) + v)


def inj(x, w):
    n = x.size(0)
    raw = torch.empty((n, 116), device=x.device, dtype=torch.float32)
    y = x.new_empty((n, 1, 4))
    _blocks[(116, n)](x, w, raw, num_warps=1, enable_fp_fusion=False)
    _end[(n,)](raw, y, num_warps=1, enable_fp_fusion=False)
    return y
