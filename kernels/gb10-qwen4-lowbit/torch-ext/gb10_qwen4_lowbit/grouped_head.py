"""Weight-only four-bit rejection index for the original BF16 greedy head.

Each group stores a signed BF16 scale and its own conservative residual norm.
The column permutation is shared by all rows and is never used for rescoring.
See SCREENING.md for error accounting.
"""

import torch
import triton
import triton.language as tl

from .winner import _lengths, _op

_GROUP = 128


@triton.jit
def _inputs(X, I, Scale, Work, Order, G: tl.constexpr):
    group = tl.program_id(0)
    off = group * G + tl.arange(0, G)
    p = tl.load(Order + off % 2048) & 2047
    x = tl.load(X + (off // 2048) * 2048 + p).to(tl.float32)
    ok = tl.abs(x) <= 4294967296.0
    u = tl.where(ok, x, 0.0)
    scale = tl.maximum(tl.max(tl.abs(u), 0) / 127.0, 1.0e-16)
    a = tl.minimum(127.0, tl.floor(tl.abs(u) / scale + 0.5))
    q = tl.where(u < 0, -a, a).to(tl.int32)
    r = u - q.to(tl.float32) * scale
    tl.store(Scale + group * 2, scale)
    tl.store(Scale + group * 2 + 1, tl.sqrt(tl.sum(u * u, 0)) * 1.02 + 1.0e-16)
    tl.store(I + off, q)
    tl.store(Work + group * 3, tl.sum(u * u, 0))
    tl.store(Work + group * 3 + 1, tl.sum(r * r, 0))
    tl.store(Work + group * 3 + 2, tl.min(ok.to(tl.int32), 0).to(tl.float32))


@triton.jit
def _save(
    Out, Y, Err, Bound, Norm, Bounds, slot, row, M: tl.constexpr, D: tl.constexpr
):
    r = tl.load(Norm + (slot % D) * 2 + 1)
    b = tl.load(Bounds + row)
    err = Err + r * b + 1.0e-10
    off = slot * M + row
    tl.store(Out + off, Y, mask=slot < D)
    tl.store(Bound + off, err, mask=slot < D)


@triton.jit
def _project(
    W,
    S,
    I,
    T,
    Norm,
    Bounds,
    Out,
    Bound,
    M: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    tid = tl.arange(0, R * 32)
    tile = tl.program_id(0) * R + tid // 32
    lane = tid % 4
    slot = (tid // 4) % 8 % D
    r = (tid // 4) % 8
    row = tile * 16 + r
    f0 = tl.full((R * 32,), 0.0, tl.float32)
    f1 = tl.full((R * 32,), 0.0, tl.float32)
    f2 = tl.full((R * 32,), 0.0, tl.float32)
    f3 = tl.full((R * 32,), 0.0, tl.float32)
    e0 = tl.full((R * 32,), 0.0, tl.float32)
    e1 = tl.full((R * 32,), 0.0, tl.float32)
    e2 = tl.full((R * 32,), 0.0, tl.float32)
    e3 = tl.full((R * 32,), 0.0, tl.float32)
    for j in range(K // G):
        a = tl.full((R * 32,), 0, tl.int32)
        b = tl.full((R * 32,), 0, tl.int32)
        c = tl.full((R * 32,), 0, tl.int32)
        d = tl.full((R * 32,), 0, tl.int32)
        for k in tl.static_range(G // 32):
            pos = j * (G // 32) + k
            base = (tile * (K // 32) + pos) * 64 + tid % 32
            a0 = tl.load(W + base)
            a1 = tl.load(W + base + 32)
            # Place each signed code in the high nibble, multiplying it
            # by 16. The stored scale compensates by the exact inverse.
            w0 = ((a0 << 4) & -252645136).to(tl.int32)
            w1 = ((a1 << 4) & -252645136).to(tl.int32)
            w2 = (a0 & -252645136).to(tl.int32)
            w3 = (a1 & -252645136).to(tl.int32)
            o = slot * (K // 4) + pos * 8 + lane
            x = tl.load(I + o)
            y = tl.load(I + o + 4)
            a, b, c, d = _op(w0, w1, w2, w3, x, y, a, b, c, d)
        addr = (tile * (K // G) + j) * 16 + r
        h0 = tl.load(S + addr)
        h1 = tl.load(S + addr + 8)
        w0 = (h0 & (-65536)).to(tl.float32, bitcast=True)
        w1 = (h1 & (-65536)).to(tl.float32, bitcast=True)
        b0 = (h0 << 16).to(tl.float32, bitcast=True)
        b1 = (h1 << 16).to(tl.float32, bitcast=True)
        loc = (lane * 2 % D) * (K // G) + j
        sx = tl.load(T + loc * 2)
        nx = tl.load(T + loc * 2 + 1)
        e0 += nx * b0
        e2 += nx * b1
        f0 += a.to(tl.float32) * (w0 * sx)
        f2 += c.to(tl.float32) * (w1 * sx)
        if D > 1:
            loc2 = ((lane * 2 + 1) % D) * (K // G) + j
            sy = tl.load(T + loc2 * 2)
            ny = tl.load(T + loc2 * 2 + 1)
            e1 += ny * b0
            e3 += ny * b1
            f1 += b.to(tl.float32) * (w0 * sy)
            f3 += d.to(tl.float32) * (w1 * sy)
    _save(Out, f0, e0, Bound, Norm, Bounds, lane * 2, row, M, D)
    _save(Out, f2, e2, Bound, Norm, Bounds, lane * 2, row + 8, M, D)
    if D > 1:
        _save(Out, f1, e1, Bound, Norm, Bounds, lane * 2 + 1, row, M, D)
        _save(Out, f3, e3, Bound, Norm, Bounds, lane * 2 + 1, row + 8, M, D)


def _codes(v):
    x = v.view(-1, _GROUP)
    flip = x.amax(-1, keepdim=True) > (-x).amax(-1, keepdim=True)
    sign = torch.where(flip, -1.0, 1.0)
    v = x * sign
    scale = (v.abs().amax(-1, keepdim=True) / 7.6).clamp_min(1.0e-16)
    codes = (v / scale).round().clamp(-8, 7)
    best = (v - codes * scale).square().sum(-1, keepdim=True)
    for start in (scale * 1.07, scale * 0.84, scale * 0.69):
        current = start
        for _ in range(4):
            trial = (v / current).round().clamp(-8, 7)
            current = (
                (v * trial).sum(-1, keepdim=True)
                / trial.square().sum(-1, keepdim=True).clamp_min(1)
            ).clamp_min(1.0e-16)
            error = (v - trial * current).square().sum(-1, keepdim=True)
            use = error < best
            scale = torch.where(use, current, scale)
            codes = torch.where(use, trial, codes)
            best = torch.minimum(best, error)
    return codes, scale * sign


def _store(codes):
    # Put each byte in warp-consumption order. The two low nibbles
    # each become signed high nibbles in the dot-product kernel.
    x = (
        codes.to(torch.int8)
        .view(-1, 2, 8, 64, 2, 4, 4)
        .permute(0, 3, 4, 1, 2, 5, 6)
        .contiguous()
        .view(-1, 4, 128)
        + 16
    )
    lo = (x[:, :2] & 15) | (x[:, 2:] << 4)
    return lo.contiguous().view(-1).view(torch.int32)


def permutation(gain, device):
    """Use the four learned RMS scales. Do not read any prompt activations."""
    if not (
        isinstance(gain, torch.Tensor)
        and gain.device == device
        and gain.dtype == torch.bfloat16
        and gain.shape == (8192,)
        and gain.layout == torch.strided
        and not gain.is_neg()
    ):
        raise ValueError(
            "Expected the final four-channel BF16 HC normalization weights"
        )
    value = (gain.float() + 1).view(4, 2048).square().mean(0).sqrt()
    if not bool(torch.isfinite(value).all()):
        raise ValueError("Expected finite final HC normalization scales")
    return (
        torch.argsort(value, descending=True, stable=True).to(torch.int32).contiguous()
    )


def pack(block, order):
    # Quantize the scale first. Bounds must describe the actual stored product.
    v = block.index_select(1, order).float()
    q, s = _codes(v)
    s = s.bfloat16().float()
    value = v.double().view(-1, _GROUP)
    qv = q.double() * s.double()
    norm = torch.linalg.vector_norm
    err = norm(value - qv, dim=1) + 5.0e-5 * norm(value, dim=1)
    a = (err * 1.01 + 1.0e-15).bfloat16().view(torch.int16).to(torch.int32)
    b = norm(qv.view(-1, 2048), dim=1)
    norms = (b * 1.001 + 1.0e-15).float()
    # BF16 stored in the high half of an FP32. The low 16 bits are
    # zero, so they can hold the positive, upward-padded error norm.
    factor = (s * 0.0625).view(-1).view(torch.int32)
    scales = (
        (factor | a).view(-1, 16, 2048 // _GROUP).transpose(1, 2).contiguous().view(-1)
    )
    return _store(q), scales, norms


def _rust(index, wide, si, scale, norm, est, bound):
    # The index is private to the projection. Its four tensors are versioned
    # by Screen. Validate the complete pointer ABI before graph capture.
    _, functions, launch = wide
    d = est.size(0)
    if (
        d not in (16, 32)
        or not est.is_cuda
        or est.device.index != torch.cuda.current_device()
    ):
        raise ValueError("Use a GB10 W4 panel on the current device")
    m = 248320
    for t, shape, dtype in (
        (index.words, (m * 256,), torch.int32),
        (index.scales, (m * 16,), torch.int32),
        (index.norms, (m,), torch.float32),
        (si, (d * 2048,), torch.int8),
        (scale, (d * 16, 2), torch.float32),
        (norm, (d, 2), torch.float32),
        (est, (d, m), torch.float32),
        (bound, (d, m), torch.float32),
    ):
        if (
            t.shape != shape
            or t.dtype != dtype
            or t.device != est.device
            or not t.is_contiguous()
            or t.is_neg()
            or t.data_ptr() % 4
        ):
            raise ValueError("Unexpected W4 projection storage")
    warps = {16: 1, 32: 16}[d]
    launch(
        functions[f"screen{d}"],
        m // (16 * warps),
        32 * warps,
        index.words,
        index.scales,
        si.view(torch.int32),
        scale,
        norm,
        index.norms,
        est,
        bound,
    )


def estimate(index, x, *, wide=None):
    k = 2048
    r, stages = 1, 3
    d = x.numel() // k
    m, g = index.norms.numel(), _GROUP
    si = x.new_empty(d * k, dtype=torch.int8)
    scale = x.new_empty((d * (k // g), 2), dtype=torch.float32)
    tmp = scale.new_empty(scale.numel() // 2, 3)
    norm = scale.new_empty(d, 2)
    _inputs[(scale.numel() // 2,)](
        x, si, scale, tmp, index.order, g, num_warps=2, enable_fp_fusion=False
    )
    _lengths[(d,)](tmp, norm, k // g, num_warps=1)
    est = norm.new_empty(d, m)
    bound = torch.empty_like(est)
    if wide is not None:
        _rust(index, wide, si, scale, norm, est, bound)
        return est, bound
    _project[(m // (r * 16),)](
        index.words,
        index.scales,
        si.view(torch.int32),
        scale,
        norm,
        index.norms,
        est,
        bound,
        m,
        k,
        g,
        d,
        r,
        num_warps=r,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    return est, bound
