"""Exact one-query GQA for the pinned GB10 CUTLASS 32x128 efficient backend.

Each of two KV heads serves eight queries. Keep the K=8 instruction, 128-key
online normalization, BF16 probability conversion and the two distinct FP32
epilogues of PyTorch's memory-efficient attention. See the experiment report.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from .checks import qualified
from .runtime import BATCHES, supported, tensor


@triton.jit
def _exp2(x):
    # Match CUDA exp2f, which avoids the hardware FTZ path on subnormals.
    tiny = x < -126.0
    y = tl.exp2(tl.where(tiny, x * 0.5, x))
    return tl.where(tiny, y * y, y)


@triton.jit
def _warp_sums(prob):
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
    return left + right


@triton.jit
def _sums(prob, z):
    sums = _warp_sums(prob)
    even, odd = tl.split(tl.reshape(sums, (2, 2)))
    w0, w2 = tl.split(even)
    w1, w3 = tl.split(odd)
    return (((z + w0) + w1) + w2) + w3


@triton.jit(do_not_specialize=["T"], do_not_specialize_on_alignment=["T"])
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


@triton.jit
def _load_wide(K, base, g, n, j, stride):
    # Read four consecutive K=8 fragments together, then put each
    # pair of BF16 elements in the lane expected by mma.sync.
    off = tl.arange(0, 128)
    pos = base + off // 16
    x = tl.load(K + (g * stride + pos) * 128 + j * 16 + off % 16, mask=pos < n, other=0)
    group = tl.reshape(tl.permute(tl.reshape(x, (8, 4, 4)), (0, 2, 1)), (32, 4))
    group = tl.reshape(group, (32, 2, 2))
    group02, group13 = tl.split(group)
    group_0, group_2 = tl.split(group02)
    group_1, group_3 = tl.split(group13)
    return group_0, group_1, group_2, group_3


@triton.jit(
    do_not_specialize=["n", "npad"], do_not_specialize_on_alignment=["n", "npad", "M"]
)
def _qk8(Q, K, M, L, n, npad):
    _qk_core(Q, K, M, L, n, npad, n)


@triton.jit
def _qk_core(Q, K, M, L, n, npad, stride):
    Q = Q.to(tl.pointer_type(tl.int32))
    K = K.to(tl.pointer_type(tl.int32))
    i = tl.program_id(0)
    g = tl.program_id(1)
    lane = tl.arange(0, 32)
    # Each lane produces two columns for each of two rows.
    h = lane // 4
    p = lane % 4
    k = i * 16 + h
    z = tl.full((32,), 0.0, tl.float32)
    a, b, c, d = z, z, z, z
    for j in tl.static_range(8):
        ua = _load_wide(K, i * 16, g, n, j, stride)
        va = _load_wide(K, i * 16 + 8, g, n, j, stride)
        for w in tl.static_range(4):
            q = tl.load(Q + (g * 8 + h) * 128 + j * 16 + w * 4 + p)
            a, b, c, d = _mma(ua[w], va[w], q, a, b, c, d)
    if M is None:
        valid = k < n
        valid2 = k + 8 < n
    else:
        M = M + (g // 2) * n
        valid = tl.load(M + k, mask=k < n, other=0)
        valid2 = tl.load(M + k + 8, mask=k + 8 < n, other=0)
    dst = L + (g * 8 + p * 2) * npad + k
    tl.store(dst, _logit(a, valid, k < n))
    tl.store(dst + npad, _logit(b, valid, k < n))
    tl.store(dst + 8, _logit(c, valid2, k + 8 < n))
    tl.store(dst + npad + 8, _logit(d, valid2, k + 8 < n))


@triton.jit
def _accumulate(previous, current, rescale, alpha, first, last):
    # CUTLASS folds the intermediate multiplication by one into FFMA.
    # The final tile instead rounds the scaled source *before* the FFMA.
    middle = tl.fma(previous, rescale, current)
    final = tl.fma(current, alpha, previous * (alpha * rescale))
    return tl.where(
        last, tl.where(first, current * alpha, final), tl.where(first, current, middle)
    )


@triton.jit
def _tile(P, V, g, h, p, d, n, T, i, stride):
    z = tl.full((32,), 0.0, tl.float32)
    r, s, t, u = z, z, z, z
    V = V.to(tl.pointer_type(tl.uint32))
    for j in tl.static_range(16):
        k = i * 128 + j * 8 + p * 2
        vv = V + (g * stride + k) * 128 + d // 2
        x = tl.load(vv, mask=k < n, other=0)
        y = tl.load(vv + 128, mask=k + 1 < n, other=0)
        a = (x & 65535) | (y << 16)
        b = (x >> 16) | (y & 0xFFFF0000)
        v = tl.load(P + h * T * 64 + i * 64 + j * 4 + p)
        r, s, t, u = _mma(a, b, v, r, s, t, u)
    return r, s, t, u


@triton.jit(do_not_specialize=["n", "T"], do_not_specialize_on_alignment=["n", "T"])
def _pv8(P, V, A, B, Y, n, T):
    _pv_core(P, V, A, B, Y, n, T, n)


@triton.jit
def _pv_core(P, V, A, B, Y, n, T, stride):
    P = P.to(tl.pointer_type(tl.int32))
    g = tl.program_id(1)
    lane = tl.arange(0, 32)
    h = g * 8 + lane // 4
    p = lane % 4
    d = tl.program_id(0) * 16 + (lane // 4) * 2
    z = tl.full((32,), 0.0, tl.float32)
    total0 = z
    total1 = z
    total2 = z
    total3 = z
    row = g * 8 + p * 2
    aa = tl.load(A + row)
    ab = tl.load(A + row + 1)
    for i in range(T):
        r, s, t, u = _tile(P, V, g, h, p, d, n, T, i, stride)
        ba = tl.load(B + row * T + i)
        bb = tl.load(B + (row + 1) * T + i)
        total0 = _accumulate(total0, r, ba, aa, i == 0, i == T - 1)
        total1 = _accumulate(total1, s, bb, ab, i == 0, i == T - 1)
        total2 = _accumulate(total2, t, ba, aa, i == 0, i == T - 1)
        total3 = _accumulate(total3, u, bb, ab, i == 0, i == T - 1)
    tl.store(Y + row * 256 + d, total0)
    tl.store(Y + row * 256 + d + 256, total1)
    tl.store(Y + row * 256 + d + 1, total2)
    tl.store(Y + row * 256 + d + 257, total3)


# Long contexts expose more parallelism by assigning each 128-key tile
# its own warp. Only maxima can be scanned freely. The denominator and
# the output still fold each tile in order, with no split-K reassociation.
@triton.jit
def _peak(L, Tile):
    t = tl.program_id(0)
    x = tl.load(L + t * 128 + tl.arange(0, 128))
    tl.store(Tile + t, tl.max(x, 0))


@triton.jit
def _max(x, y):
    return tl.maximum(x, y)


@triton.jit(do_not_specialize=["T"], do_not_specialize_on_alignment=["T"])
def _scan(Tile, M, T, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    x = tl.load(Tile + h * T + i, mask=i < T, other=-float("inf"))
    peak = tl.associative_scan(x, 0, _max)
    tl.store(M + h * T + i, peak, mask=i < T)


@triton.jit(do_not_specialize=["T"], do_not_specialize_on_alignment=["T"])
def _parts(L, M, P, B, S, T):
    _parts_core(L, M, P, B, S, T, tl.num_programs(0) // T)


@triton.jit
def _parts_core(L, M, P, B, S, T, heads):
    t = tl.program_id(0)
    off = t * 128 + tl.arange(0, 128)
    x = tl.load(L + off)
    peak = tl.load(M + t)
    last = tl.load(M + t - 1, mask=t % T != 0, other=-float("inf"))
    scale = tl.where(peak > last, _exp2(last - peak), 1.0)
    prob = _exp2(x - tl.where(peak == -float("inf"), 0.0, peak))
    tl.store(P + off, prob)
    tl.store(B + t, scale)
    vals = _warp_sums(prob)
    tl.store(S + ((t % T) * heads + t // T) * 4 + tl.arange(0, 4), vals)


@triton.jit(do_not_specialize=["T"], do_not_specialize_on_alignment=["T"])
def _reduce(S, B, A, T):
    h = tl.program_id(0) * 16 + tl.arange(0, 16)
    z = tl.full((16,), 0.0, tl.float32)
    for t in tl.range(T, loop_unroll_factor=8):
        start = S + (t * tl.num_programs(0) * 16 + h) * 4
        scale = tl.load(B + h * T + t)
        a = tl.load(start)
        b = tl.load(start + 1)
        c = tl.load(start + 2)
        d = tl.load(start + 3)
        z = (((z * scale + a) + b) + c) + d
    denom = tl.where(z == 0, 1.0, z)
    tl.store(A + h, tl.div_rn(tl.full((16,), 1.0, tl.float32), denom))


@triton.jit(do_not_specialize=["n", "T"], do_not_specialize_on_alignment=["n", "T"])
def _pv_part(P, V, U, n, T):
    _pv_tile(P, V, U, n, T, tl.program_id(2), n)


@triton.jit
def _pv_tile(P, V, U, n, T, i, stride):
    P = P.to(tl.pointer_type(tl.int32))
    g = tl.program_id(1)
    lane = tl.arange(0, 32)
    h = g * 8 + lane // 4
    p = lane % 4
    d = tl.program_id(0) * 32 + (lane // 4) * 4
    row = g * 8 + p * 2
    z = tl.full((32,), 0.0, tl.float32)
    # Read two pairs of V columns with each load. The two independent
    # accumulators retain the original 16 K=8 instructions per tile.
    V = V.to(tl.pointer_type(tl.uint32))
    r0, s0, t0, u0 = z, z, z, z
    r1, s1, t1, u1 = z, z, z, z
    col = tl.arange(0, 2)
    for j in tl.static_range(16):
        k = i * 128 + j * 8 + p * 2
        vv = V + (g * stride + k) * 128 + d // 2
        x = tl.load(vv[:, None] + col[None, :], mask=k[:, None] < n, other=0)
        y = tl.load(vv[:, None] + col[None, :] + 128, mask=k[:, None] + 1 < n, other=0)
        a = (x & 65535) | (y << 16)
        b = (x >> 16) | (y & 0xFFFF0000)
        v = tl.load(P + h * T * 64 + i * 64 + j * 4 + p)
        a_0, a_1 = tl.split(a)
        b_0, b_1 = tl.split(b)
        r0, s0, t0, u0 = _mma(a_0, b_0, v, r0, s0, t0, u0)
        r1, s1, t1, u1 = _mma(a_1, b_1, v, r1, s1, t1, u1)
    addr = U + (i * tl.num_programs(1) * 8 + row) * 256 + d
    tl.store(addr + 0, r0)
    tl.store(addr + 256, s0)
    tl.store(addr + 1, t0)
    tl.store(addr + 257, u0)
    tl.store(addr + 2, r1)
    tl.store(addr + 258, s1)
    tl.store(addr + 3, t1)
    tl.store(addr + 259, u1)


@triton.jit(do_not_specialize=["T"], do_not_specialize_on_alignment=["T"])
def _combine(U, A, B, Y, T, BS: tl.constexpr):
    h = tl.program_id(1)
    d = tl.program_id(0) * BS + tl.arange(0, BS)
    row = h * 256 + d
    v = tl.load(U + row)
    for i in tl.range(1, T - 1, loop_unroll_factor=8):
        scale = tl.load(B + h * T + i)
        data = tl.load(U + i * tl.num_programs(1) * 256 + row)
        v = tl.fma(v, scale, data)
    alpha = tl.load(A + h)
    beta = tl.load(B + h * T + T - 1)
    last = tl.load(U + (T - 1) * tl.num_programs(1) * 256 + row)
    v = tl.fma(alpha, last, v * (alpha * beta))
    tl.store(Y + row, v)


_compiled = {}
_parallel = {}
_SPLIT_AFTER = 5120
_TILED_AFTER_TOTAL = 10240
# With eight rows, the original backend wins on long contexts.
_EIGHT_ROW_LIMIT = 1024
_MAX_KEYS = 1 << 20


@lru_cache(maxsize=64)
def _split_grid(plan, t, batch):
    peak, scan, parts, reduce, pv, combine = plan
    return (
        peak[(t * 16 * batch, 1, 1)],
        scan[(16 * batch, 1, 1)],
        parts[(t * 16 * batch, 1, 1)],
        reduce[(batch, 1, 1)],
        pv[(8, 2 * batch, t)],
        combine[(8, 16 * batch, 1)],
    )


def _parallel_tiles(logits, prob, v, alpha, scale, out, n, t):
    device = logits.device
    batch = v.size(0)
    # The launch grid changes with batch and length. Kernels themselves
    # take generic int32 arguments, so only scan width specializes the plan.
    scan_size = 128 if t <= 128 else 8192
    key = (device, scan_size)
    scratch = torch.empty_like(scale)
    peaks = torch.empty_like(scale)
    sums = torch.empty((t, 16 * batch, 4), device=device, dtype=torch.float32)
    partials = torch.empty((t, 16 * batch, 256), device=device, dtype=torch.float32)
    plan = _parallel.get(key)
    if plan is None:
        opt = {"num_warps": 1, "enable_fp_fusion": False}
        a = _peak[(16 * batch * t,)](logits, scratch, **opt)
        b = _scan[(16 * batch,)](
            scratch, peaks, t, scan_size, num_warps=4, enable_fp_fusion=False
        )
        c = _parts[(16 * batch * t,)](logits, peaks, prob, scale, sums, t, **opt)
        d = _reduce[(batch,)](sums, scale, alpha, t, **opt)
        e = _pv_part[(8, 2 * batch, t)](prob, v, partials, n, t, **opt)
        f = _combine[(8, 16 * batch)](partials, alpha, scale, out, t, 32, **opt)
        _parallel[key] = (a, b, c, d, e, f)
    else:
        peak, scan, parts, reduce, pv, combine = _split_grid(plan, t, batch)
        peak(logits, scratch)
        scan(scratch, peaks, t)
        parts(logits, peaks, prob, scale, sums, t)
        reduce(sums, scale, alpha, t)
        pv(prob, v, partials, n, t)
        combine(partials, alpha, scale, out, t)


@lru_cache(maxsize=64)
def _qk_grid(compiled, tiles, batch):
    return compiled[(tiles * 8, 2 * batch, 1)]


def _decode(q, k, v, mask):
    batch = q.size(0)
    n = k.size(-2)
    tiles = triton.cdiv(n, 128)
    logits = torch.empty(
        (16 * batch, tiles * 128), device=q.device, dtype=torch.float32
    )
    prob = torch.empty_like(logits, dtype=q.dtype)
    alpha = torch.empty((16 * batch,), device=q.device, dtype=torch.float32)
    scale = torch.empty((16 * batch, tiles), device=q.device, dtype=torch.float32)
    out = torch.empty((batch, 1, 16, 256), device=q.device, dtype=q.dtype)
    first = (q, k, mask, logits, n, tiles * 128)
    second = (logits, prob, alpha, scale, tiles)
    third = (prob, v, alpha, scale, out, n, tiles)
    key = (q.device, batch)
    plan = _compiled.get(key)
    if n > _SPLIT_AFTER or batch * n > _TILED_AFTER_TOTAL:
        if plan is None:
            _qk8[(tiles * 8, 2 * batch)](*first, num_warps=1, enable_fp_fusion=False)
        else:
            _qk_grid(plan[0], tiles, batch)(*first)
        _parallel_tiles(logits, prob, v, alpha, scale, out, n, tiles)
        return out
    if plan is None:
        # Lengths are ordinary int32 arguments. The aligned Q/K/V and
        # freshly allocated buffers are the only alignment assumptions.
        a = _qk8[(tiles * 8, 2 * batch)](*first, num_warps=1, enable_fp_fusion=False)
        b = _soft[(16 * batch,)](*second, num_warps=1, enable_fp_fusion=False)
        c = _pv8[(16, 2 * batch)](*third, num_warps=1, enable_fp_fusion=False)
        _compiled[key] = (a, b[(16 * batch, 1, 1)], c[(16, 2 * batch, 1)])
    else:
        a, soft, pv = plan
        _qk_grid(a, tiles, batch)(*first)
        soft(*second)
        pv(*third)
    return out


def eligible(q, k, v, mask):
    batch = q.size(0)
    n = k.size(-2)
    device = q.device
    if (
        batch not in BATCHES
        or not 1 <= n <= _MAX_KEYS // batch
        or (batch == 8 and n > _EIGHT_ROW_LIMIT)
        or not supported(q)
        or torch.are_deterministic_algorithms_enabled()
        or not tensor(q, device, torch.bfloat16, (batch, 16, 1, 256))
        or not tensor(k, device, torch.bfloat16, (batch, 2, n, 256))
        or not tensor(v, device, torch.bfloat16, (batch, 2, n, 256))
        or any(x.data_ptr() % 16 for x in (q, k, v))
        or not tensor(mask, device, torch.bool, (batch, 1, 1, n))
    ):
        return False
    # Ask the dispatcher about the original packed call, without evaluating it.
    backend = torch._fused_sdp_choice(
        q.view(batch, 2, 8, 256), k, v, mask, scale=0.0625
    )
    return backend == int(
        torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION
    ) and qualified("sdpa", device, batch)


def _shared(q, k, v, mask):
    """Use two independent groups of eight heads, without expanding KV storage."""
    tokens = q.size(2)
    out = torch.nn.functional.scaled_dot_product_attention(
        q.view(2, 8, tokens, 256),
        k.transpose(0, 1).expand(2, 8, -1, -1),
        v.transpose(0, 1).expand(2, 8, -1, -1),
        mask,
        scale=0.0625,
    )
    return out.permute(2, 0, 1, 3).reshape(1, tokens, 16, 256).contiguous()


def can_share(q, k, v, mask):
    """Only for a short append to a longer single-row cache."""
    device = q.device
    tokens, length = q.size(2), k.size(2)
    if (
        not 2 <= tokens <= min(512, length // 2)
        or not 256 <= length <= _MAX_KEYS
        or not tensor(q, device, torch.bfloat16, (1, 16, tokens, 256))
        or not tensor(k, device, q.dtype, (1, 2, length, 256))
        or v.device != device
        or v.dtype != q.dtype
        or v.shape != k.shape
        or v.is_neg()
        or not (v.is_contiguous() or v.transpose(1, 2).is_contiguous())
        or any(t.data_ptr() % 16 for t in (q, k, v))
        or not tensor(mask, device, torch.bool, (1, 1, tokens, length))
        or torch.are_deterministic_algorithms_enabled()
    ):
        return False
    # Check the backend on the original logical shape and on the shared
    # views. Broadcast one head for the shape probe to avoid KV copies.
    efficient = int(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION)
    return (
        torch._fused_sdp_choice(
            q,
            k[:, :1].expand(1, 16, -1, -1),
            v[:, :1].expand(1, 16, -1, -1),
            mask,
            scale=0.0625,
        )
        == efficient
        and torch._fused_sdp_choice(
            q.view(2, 8, tokens, 256),
            k.transpose(0, 1).expand(2, 8, -1, -1),
            v.transpose(0, 1).expand(2, 8, -1, -1),
            mask,
            scale=0.0625,
        )
        == efficient
        and qualified("shared", device)
    )


def decode_attention(query, key, value, mask):
    """Packed SDPA with 16 query heads, two KV heads and a shared boolean mask.

    Accept (B,16,1,256), two (B,2,N,256) tensors and (B,1,1,N).
    Return (B,16,1,256). Calls the original SDPA when not qualified.
    """
    batch = query.size(0) if query.ndim else 0
    if (
        query.shape != (batch, 16, 1, 256)
        or key.ndim != 4
        or key.shape[:2] != (batch, 2)
        or key.shape[-1] != 256
        or value.shape != key.shape
        or mask.shape != (batch, 1, 1, key.shape[-2])
        or mask.dtype != torch.bool
    ):
        raise ValueError(
            "Expected one query with 16 heads, two KV heads and a shared boolean mask"
        )
    if eligible(query, key, value, mask):
        return _decode(query, key, value, mask).transpose(1, 2)
    return torch.nn.functional.scaled_dot_product_attention(
        query.reshape(batch, 2, 8, 256), key, value, mask, scale=0.0625
    ).reshape_as(query)
