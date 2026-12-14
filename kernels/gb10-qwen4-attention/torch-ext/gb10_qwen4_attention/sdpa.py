"""Exact one-query GQA for the pinned GB10 CUTLASS 32x128 efficient backend.

Each of two KV heads serves eight queries. Keep the K=8 instruction, 128-key
online normalization, BF16 probability conversion and the two distinct FP32
epilogues of PyTorch's memory-efficient attention. See the experiment report.
"""

import torch
import triton
import triton.language as tl

from .checks import qualified
from .runtime import supported, tensor


@triton.jit
def _exp2(x):
    # Match CUDA exp2f, which avoids the hardware FTZ path on subnormals.
    tiny = x < -126.0
    y = tl.exp2(tl.where(tiny, x * 0.5, x))
    return tl.where(tiny, y * y, y)


@triton.jit
def _sums(prob, z):
    # [4 warps, 4 rounds, 4 lanes, 2 neighbors]
    layout = tl.reshape(prob, (4, 4, 4, 2))
    even, odd = tl.split(tl.permute(layout, (0, 2, 1, 3)))
    # Each lane sums (0,1), (8,9), (16,17), (24,25) in order.
    low_even, high_even = tl.split(tl.reshape(even, (4, 4, 2, 2)))
    low_odd, high_odd = tl.split(tl.reshape(odd, (4, 4, 2, 2)))
    x0, x4 = tl.split(low_even)
    x1, x5 = tl.split(low_odd)
    x2, x6 = tl.split(high_even)
    x3, x7 = tl.split(high_odd)
    lane = ((((((x0 + x1) + x2) + x3) + x4) + x5) + x6) + x7
    # The two XOR shuffles pair neighbors first, then the halves.
    lo, hi = tl.split(tl.reshape(lane, (4, 2, 2)))
    left, right = tl.split(lo + hi)
    even, odd = tl.split(tl.reshape(left + right, (2, 2)))
    w0, w2 = tl.split(even)
    w1, w3 = tl.split(odd)
    return (((z + w0) + w1) + w2) + w3


@triton.jit(do_not_specialize=["T"])
def _soft(L, P, A, B, T):
    h = tl.program_id(0)
    z = 0.0
    mx = -float("inf")
    for i in range(T):
        off = (h * T + i) * 128 + tl.arange(0, 128)
        x = tl.load(L + off)
        peak = tl.maximum(tl.max(x, axis=0), mx)
        scale = tl.where(peak > mx, _exp2(mx - peak), 1.0)
        prob = _exp2(x - tl.where(peak == -float("inf"), 0.0, peak))
        z = _sums(prob, z * scale)
        tl.store(P + off, prob)
        tl.store(B + h * T + i, scale)
        mx = peak
    z = tl.where(z == 0, 1.0, z)
    alpha = tl.div_rn(tl.full((), 1.0, tl.float32), z)
    tl.store(A + h, alpha)


@triton.jit
def _mma(a, b, c, w, x, y, z):
    # One warp with 32 scalar lanes. A and B are pairs of BF16 bits.
    # A normal tl.dot on this target uses K=16 and changes the rounding.
    return tl.inline_asm_elementwise(
        asm="""mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32
            {$0, $1, $2, $3}, {$4, $5}, {$6}, {$7, $8, $9, $10};""",
        constraints="=f,=f,=f,=f,r,r,r,f,f,f,f",
        args=[a, b, c, w, x, y, z],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _logit(product, valid, exists):
    # A masked NaN must still propagate. Only the padding in the last
    # 128-key tile has no product at all.
    bias = tl.where(valid, 0.0, -float("inf"))
    return tl.where(exists, product * 0.0625 + bias, -float("inf")) * 1.4426950408889634


@triton.jit(do_not_specialize=["n", "npad"])
def _qk8(Q, K, M, L, n, npad):
    i = tl.program_id(0)
    g = tl.program_id(1)
    lane = tl.arange(0, 32)
    # Each lane produces two columns for each of two rows.
    h = lane // 4
    p = lane % 4
    k = i * 16 + h
    z = tl.full((32,), 0.0, tl.float32)
    a, b, c, d = z, z, z, z
    for j in tl.static_range(32):
        off = j * 4 + p
        u = tl.load(K + (g * n + k) * 128 + off, mask=k < n, other=0)
        v = tl.load(K + (g * n + k + 8) * 128 + off, mask=k + 8 < n, other=0)
        q = tl.load(Q + (g * 8 + h) * 128 + off)
        a, b, c, d = _mma(u, v, q, a, b, c, d)
    valid = tl.load(M + k, mask=k < n, other=0)
    valid2 = tl.load(M + k + 8, mask=k + 8 < n, other=0)
    dst = L + (g * 8 + p * 2) * npad + k
    tl.store(dst, _logit(a, valid, k < n))
    tl.store(dst + npad, _logit(b, valid, k < n))
    tl.store(dst + 8, _logit(c, valid2, k + 8 < n))
    tl.store(dst + npad + 8, _logit(d, valid2, k + 8 < n))


@triton.jit
def _packed(a, b):
    lo = a.to(tl.uint16, bitcast=True).to(tl.uint32)
    hi = b.to(tl.uint16, bitcast=True).to(tl.uint32)
    return lo | hi << 16


@triton.jit
def _accumulate(previous, current, rescale, alpha, first, last):
    # CUTLASS folds the intermediate multiplication by one into FFMA.
    # The final tile instead rounds the scaled source *before* the FFMA.
    middle = tl.fma(previous, rescale, current)
    final = tl.fma(current, alpha, previous * (alpha * rescale))
    return tl.where(
        last, tl.where(first, current * alpha, final), tl.where(first, current, middle)
    )


@triton.jit(do_not_specialize=["n", "T"])
def _pv8(P, V, A, B, Y, n, T):
    g = tl.program_id(1)
    lane = tl.arange(0, 32)
    h = g * 8 + lane // 4
    p = lane % 4
    d = tl.program_id(0) * 16 + lane // 4
    z = tl.full((32,), 0.0, tl.float32)
    total0 = z
    total1 = z
    total2 = z
    total3 = z
    row = g * 8 + p * 2
    aa = tl.load(A + row)
    ab = tl.load(A + row + 1)
    for i in range(T):
        r, s, t, u = z, z, z, z
        for j in tl.static_range(16):
            k = i * 128 + j * 8 + p * 2
            vv = V + (g * n + k) * 256 + d
            a = tl.load(vv, mask=k < n, other=0.0)
            b = tl.load(vv + 256, mask=k + 1 < n, other=0.0)
            c = tl.load(vv + 8, mask=k < n, other=0.0)
            e = tl.load(vv + 264, mask=k + 1 < n, other=0.0)
            v = tl.load(P + h * T * 64 + i * 64 + j * 4 + p)
            r, s, t, u = _mma(_packed(a, b), _packed(c, e), v, r, s, t, u)
        ba = tl.load(B + row * T + i)
        bb = tl.load(B + (row + 1) * T + i)
        total0 = _accumulate(total0, r, ba, aa, i == 0, i == T - 1)
        total1 = _accumulate(total1, s, bb, ab, i == 0, i == T - 1)
        total2 = _accumulate(total2, t, ba, aa, i == 0, i == T - 1)
        total3 = _accumulate(total3, u, bb, ab, i == 0, i == T - 1)
    tl.store(Y + row * 256 + d, total0)
    tl.store(Y + row * 256 + d + 256, total1)
    tl.store(Y + row * 256 + d + 8, total2)
    tl.store(Y + row * 256 + d + 264, total3)


def _decode(q, k, v, mask):
    n = k.size(-2)
    tiles = triton.cdiv(n, 128)
    logits = torch.empty((16, tiles * 128), device=q.device, dtype=torch.float32)
    prob = torch.empty_like(logits, dtype=q.dtype)
    alpha = torch.empty((16,), device=q.device, dtype=torch.float32)
    scale = torch.empty((16, tiles), device=q.device, dtype=torch.float32)
    out = torch.empty((1, 1, 16, 256), device=q.device, dtype=q.dtype)
    # Packed views just reinterpret adjacent BF16 elements as an MMA operand.
    qi = q.view(16, 256).view(torch.int32)
    ki = k.view(-1, 256).view(torch.int32)
    _qk8[(tiles * 8, 2)](
        qi, ki, mask, logits, n, tiles * 128, num_warps=1, enable_fp_fusion=False
    )
    _soft[(16,)](logits, prob, alpha, scale, tiles, num_warps=1, enable_fp_fusion=False)
    _pv8[(16, 2)](
        prob.view(torch.int32),
        v,
        alpha,
        scale,
        out,
        n,
        tiles,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out


def eligible(q, k, v, mask):
    n = k.size(-2)
    device = q.device
    if (
        not 1 <= n <= 65536
        or not supported(q)
        or torch.are_deterministic_algorithms_enabled()
        or not tensor(q, device, torch.bfloat16, (1, 16, 1, 256))
        or not tensor(k, device, torch.bfloat16, (1, 2, n, 256))
        or not tensor(v, device, torch.bfloat16, (1, 2, n, 256))
        or any(x.data_ptr() % 16 for x in (q, k, v))
        or not tensor(mask, device, torch.bool, (1, 1, 1, n))
    ):
        return False
    # Ask the dispatcher about the original packed call, without evaluating it.
    backend = torch._fused_sdp_choice(q.view(1, 2, 8, 256), k, v, mask, scale=0.0625)
    return backend == int(
        torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION
    ) and qualified("sdpa", device)


def decode_attention(query, key, value, mask):
    """Packed SDPA with 16 query heads, two KV heads and a shared boolean mask.

    Accept (1,16,1,256), two (1,2,N,256) tensors and (1,1,1,N).
    Return (1,16,1,256). Calls the original SDPA when not qualified.
    """
    if (
        query.shape != (1, 16, 1, 256)
        or key.ndim != 4
        or key.shape[:2] != (1, 2)
        or key.shape[-1] != 256
        or value.shape != key.shape
        or mask.shape != (1, 1, 1, key.shape[-2])
        or mask.dtype != torch.bool
    ):
        raise ValueError(
            "Expected one query with 16 heads, two KV heads and a shared boolean mask"
        )
    if eligible(query, key, value, mask):
        return _decode(query, key, value, mask).transpose(1, 2)
    return torch.nn.functional.scaled_dot_product_attention(
        query.reshape(1, 2, 8, 256), key, value, mask, scale=0.0625
    ).reshape_as(query)
