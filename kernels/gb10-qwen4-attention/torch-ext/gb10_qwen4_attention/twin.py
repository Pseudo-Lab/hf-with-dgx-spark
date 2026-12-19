"""Pair consecutive queries per warp. Keep the single-row K=8 reductions."""

import triton
import triton.language as tl

from .sdpa import _logit, _mma


@triton.jit
def _safe_load(Read, K, base, g, n, j, stride):
    # Read four consecutive K=8 fragments together, then put each
    # pair of BF16 elements in the lane expected by mma.sync.
    off = tl.arange(0, 128)
    pos = base + off // 16
    if Read is None:
        active = pos < n
    else:
        active = tl.load(Read + pos)
    x = tl.load(K + (g * stride + pos) * 128 + j * 16 + off % 16, mask=active, other=0)
    group = tl.reshape(tl.permute(tl.reshape(x, (8, 4, 4)), (0, 2, 1)), (32, 4))
    group = tl.reshape(group, (32, 2, 2))
    group02, group13 = tl.split(group)
    group_0, group_2 = tl.split(group02)
    group_1, group_3 = tl.split(group13)
    return group_0, group_1, group_2, group_3


@triton.jit
def _save(scores, mask, L, h, p, k, n, stride, g):
    a, b, c, d = scores
    if mask is None:
        live = k < n
        next_live = k + 8 < n
    else:
        live = tl.load(mask + k, mask=k < n, other=0)
        next_live = tl.load(mask + k + 8, mask=k + 8 < n, other=0)
    off = L + (g * 8 + p * 2) * stride + k
    tl.store(off, _logit(a, live, k < n))
    tl.store(off + stride, _logit(b, live, k < n))
    tl.store(off + 8, _logit(c, next_live, k + 8 < n))
    tl.store(off + stride + 8, _logit(d, next_live, k + 8 < n))


@triton.jit
def _score(
    Q,
    K,
    M,
    L,
    Pos,
    Read,
    cap: tl.constexpr,
    count: tl.constexpr,
    fused: tl.constexpr,
):
    nlanes: tl.constexpr = (count + 1) // 2 if fused else count
    g = tl.program_id(1)
    j = tl.program_id(0) % nlanes
    tile = tl.program_id(0) // nlanes
    if fused:
        j = j * 2
    start = tl.load(Pos).to(tl.int32)
    n = start + j + 1
    if fused:
        m = start + tl.minimum(j + 2, count)
    else:
        m = n
    if tile * 16 < ((m + 127) // 128) * 128:
        q = Q.to(tl.pointer_type(tl.int32)) + j * 2048
        key = K.to(tl.pointer_type(tl.int32))
        lane = tl.arange(0, 32)
        h = lane // 4
        p = lane % 4
        k = tile * 16 + h
        z = tl.full((32,), 0.0, tl.float32)
        a, b, c, d = z, z, z, z
        a1, b1, c1, d1 = z, z, z, z
        access = None
        if Read is not None:
            access = Read + (j // 2 if fused else j) * cap
        for r in tl.static_range(8):
            u = _safe_load(access, key, tile * 16, g, m, r, cap)
            v = _safe_load(access, key, tile * 16 + 8, g, m, r, cap)
            for w in tl.static_range(4):
                col = (g * 8 + h) * 128 + r * 16 + w * 4 + p
                x = tl.load(q + col)
                a, b, c, d = _mma(u[w], v[w], x, a, b, c, d)
                if fused:
                    y = tl.load(q + col + 2048, mask=j + 1 < count, other=0)
                    a1, b1, c1, d1 = _mma(u[w], v[w], y, a1, b1, c1, d1)
        if tile * 16 < ((n + 127) // 128) * 128:
            if M is None:
                _save(
                    (a, b, c, d),
                    None,
                    L + 16 * j * cap,
                    h,
                    p,
                    k,
                    n,
                    ((n + 127) // 128) * 128,
                    g,
                )
            else:
                _save(
                    (a, b, c, d),
                    M + j * cap,
                    L + 16 * j * cap,
                    h,
                    p,
                    k,
                    n,
                    ((n + 127) // 128) * 128,
                    g,
                )
        if fused:  # noqa: SIM102 - compile-time flag guards the second accumulator
            if j + 1 < count:
                if M is None:
                    _save(
                        (a1, b1, c1, d1),
                        None,
                        L + 16 * (j + 1) * cap,
                        h,
                        p,
                        k,
                        m,
                        ((m + 127) // 128) * 128,
                        g,
                    )
                else:
                    _save(
                        (a1, b1, c1, d1),
                        M + (j + 1) * cap,
                        L + 16 * (j + 1) * cap,
                        h,
                        p,
                        k,
                        m,
                        ((m + 127) // 128) * 128,
                        g,
                    )


def score(q, k, mask, logits, position, cap, opt, read=None):
    d = q.size(0)
    pair = d > 1
    groups = (d + 1) // 2 if pair else d
    _score[(cap // 16 * groups, 2)](
        q, k, mask, logits, position, read, cap, d, pair, **opt
    )


@triton.jit
def _prod_half(x, y, P, h, T, i, j, p, acc):
    a = (x & 65535) | (y << 16)
    b = (x >> 16) | (y & 0xFFFF0000)
    v = tl.load(P + h * T * 64 + i * 64 + j * 4 + p, mask=i < T, other=0)
    a0, a1 = tl.split(a)
    b0, b1 = tl.split(b)
    r0, s0, t0, u0, r1, s1, t1, u1 = acc
    r0, s0, t0, u0 = _mma(a0, b0, v, r0, s0, t0, u0)
    r1, s1, t1, u1 = _mma(a1, b1, v, r1, s1, t1, u1)
    return r0, s0, t0, u0, r1, s1, t1, u1


@triton.jit
def _emit(U, i, row, d, acc):
    r0, s0, t0, u0, r1, s1, t1, u1 = acc
    dest = U + (i * 16 + row) * 256 + d
    tl.store(dest, r0)
    tl.store(dest + 256, s0)
    tl.store(dest + 1, t0)
    tl.store(dest + 257, u0)
    tl.store(dest + 2, r1)
    tl.store(dest + 258, s1)
    tl.store(dest + 3, t1)
    tl.store(dest + 259, u1)


@triton.jit
def _twin(P, V, U, Position, Read, cap: tl.constexpr):
    # Pair complete adjacent rows. Hide all uncommitted values.
    g = tl.program_id(1)
    pslot = tl.program_id(2)
    pairs = tl.num_programs(2) // (cap // 128)
    j = (pslot % pairs) * 2
    i = pslot // pairs
    n = tl.load(Position).to(tl.int32) + j + 1
    if i * 128 < n + 1:
        prob = P.to(tl.pointer_type(tl.int32)) + j * 8 * cap
        val = V.to(tl.pointer_type(tl.uint32))
        lane = tl.arange(0, 32)
        h = g * 8 + lane // 4
        p = lane % 4
        d = tl.program_id(0) * 32 + (lane // 4) * 4
        row = g * 8 + p * 2
        z = tl.full((32,), 0.0, tl.float32)
        a = (z, z, z, z, z, z, z, z)
        b = (z, z, z, z, z, z, z, z)
        col = tl.arange(0, 2)
        for r in tl.static_range(16):
            k = i * 128 + r * 8 + p * 2
            v = val + (g * cap + k) * 128 + d // 2
            if Read is None:
                active = k < n + 1
                next_active = k + 1 < n + 1
            else:
                active = tl.load(Read + (j // 2) * cap + k)
                next_active = tl.load(Read + (j // 2) * cap + k + 1)
            x = tl.load(v[:, None] + col[None, :], mask=active[:, None], other=0)
            y = tl.load(
                v[:, None] + col[None, :] + 128, mask=next_active[:, None], other=0
            )
            # When n is a tile boundary, the extra row in the second
            # query belongs to a separate tile. Its first result is unused.
            x0 = tl.where(k[:, None] < n, x, 0)
            y0 = tl.where(k[:, None] + 1 < n, y, 0)
            a = _prod_half(x0, y0, prob, h, (n + 127) // 128, i, r, p, a)
            b = _prod_half(x, y, prob + 8 * cap, h, (n + 128) // 128, i, r, p, b)
        out = U + j * (cap // 128) * 4096
        _emit(out, i, row, d, a)
        _emit(out + (cap // 128) * 4096, i, row, d, b)


def products(p, v, u, pos, cap, options, read=None):
    count = p.size(0)
    assert count % 2 == 0 and count >= 2
    _twin[(8, 2, (count // 2) * (cap // 128))](p, v, u, pos, read, cap, **options)
