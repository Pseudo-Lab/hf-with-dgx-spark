"""Chunk preparation, unit-triangular solves and ordered state updates."""

import torch
import triton
import triton.language as tl

from . import chunk_scan, delta_prefix, fused, prompt
from .runtime import BATCHES, supported, tensor


@triton.jit
def _unit(x):
    # The FP32 sum is on a contiguous width-128 axis after the reference
    # transpose and conversion. Adjacent four-lane groups are sequential.
    even, odd = tl.split(tl.reshape(x * x, (32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    total = ((a + b) + c) + d
    for i in tl.static_range(5):
        lo, hi = tl.split(tl.trans(tl.reshape(total, (2, 16 >> i))))
        total = lo + hi
    return x * tl.rsqrt(tl.sum(total, axis=0) + 1.0e-6)


@triton.jit(
    do_not_specialize=["tokens", "padded", "time_stride", "channels", "row_stride"]
)
def _pack(
    Q, K, V, Beta, Qout, Kout, KB, VB, tokens, padded, time_stride, channels, row_stride
):
    row = tl.program_id(1)
    src = row * row_stride
    Q += src
    K += src
    V += src
    Beta += row * tokens * 32
    pid = tl.program_id(0)
    t = pid % padded
    h = pid // padded
    col = tl.arange(0, 128)
    offset = t * time_stride + (h * 128 + col) * channels
    q = tl.load(Q + offset, mask=t < tokens, other=0.0).to(tl.float32)
    k = tl.load(K + offset, mask=t < tokens, other=0.0).to(tl.float32)
    q = _unit(q) * 0.08838834764831845
    k = _unit(k)
    # Read each Q/K head once. Two value heads share it.
    for i in tl.static_range(2):
        head = h * 2 + i
        beta = tl.load(Beta + t * 32 + head, mask=t < tokens, other=0.0).to(tl.float32)
        v = tl.load(
            V + t * time_stride + (head * 128 + col) * channels,
            mask=t < tokens,
            other=0.0,
        ).to(tl.float32)
        dst = ((row * 32 + head) * padded + t) * 128 + col
        tl.store(Qout + dst, q)
        tl.store(Kout + dst, k)
        tl.store(KB + dst, k * beta)
        tl.store(VB + dst, v * beta)


@triton.jit
def _scale(Q, K, KB, MulQ, MulK):
    t = tl.program_id(0)
    off = t * 128 + tl.arange(0, 128)
    q = tl.load(Q + off)
    k = tl.load(K + off)
    b = tl.load(KB + off)
    qm = tl.load(MulQ + t)
    km = tl.load(MulK + t)
    tl.store(Q + off, q * qm)
    tl.store(K + off, k * km)
    tl.store(KB + off, b * qm)


@triton.jit(do_not_specialize=["chunks", "index"])
def _state(State, Update, Decay, chunks, index):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    old = tl.load(State + i)
    fresh = tl.load(Update + i)
    decay = tl.load(Decay + (i // 16384) * chunks + index)
    tl.store(Update + i, old * decay + fresh)


@triton.jit(do_not_specialize=["tokens", "index"])
def _read(Inter, Intra, Result, tokens, index):
    i = tl.program_id(0)
    t = index * 64 + i % 64
    h = (i // 64) % 32
    row = i // 2048
    col = tl.arange(0, 128)
    a = tl.load(Inter + i * 128 + col)
    b = tl.load(Intra + i * 128 + col)
    tl.store(Result + ((row * tokens + t) * 32 + h) * 128 + col, a + b, mask=t < tokens)


def _cumulative(g):
    batch, tokens = g.shape[:2]
    chunks = triton.cdiv(tokens, 64)
    decays = torch.nn.functional.pad(
        g.transpose(1, 2).contiguous(), (0, chunks * 64 - tokens)
    )
    return decays.view(batch, 32, chunks, 64).cumsum(-1)


def _inputs(query, key, value, g, beta, cum=None):
    batch, tokens = query.shape[:2]
    chunks = triton.cdiv(tokens, 64)
    padded = chunks * 64
    if cum is None:
        cum = _cumulative(g)
    device = query.device
    shape = (batch, 32, chunks, 64, 128)
    q, k, kb, vb = [
        torch.empty(shape, dtype=torch.float32, device=device) for _ in range(4)
    ]
    _pack[(16 * padded, batch)](
        query,
        key,
        value,
        beta,
        q,
        k,
        kb,
        vb,
        tokens,
        padded,
        query.stride(1),
        query.stride(-1),
        query.stride(0) if batch > 1 else 0,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return q, k, kb, vb, cum


def _multipliers(cum):
    device = cum.device
    mask = torch.ones((64, 64), device=device, dtype=torch.bool).triu(1)
    pair = (
        (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill_(mask, -float("inf")).exp_()
    )
    mul_q = cum.exp()
    mul_k = (cum[..., -1:] - cum).exp_()
    return pair, mul_q, mul_k


def _separate(query, key, value, g, beta, cum, strict):
    batch, tokens = query.shape[:2]
    q, k, kb, vb, cum = _inputs(query, key, value, g, beta, cum)
    chunks = q.size(2)
    pair, mul_q, mul_k = _multipliers(cum)
    result = prompt.equations(q, k, kb, mul_q, mul_k, pair, tokens)
    if result is None:
        if strict:
            return None
        kt = k.transpose(-1, -2)
        system = (kb @ kt).mul_(pair)
        intra = (q @ kt).mul_(pair)
        _scale[(batch * 32 * chunks * 64,)](
            q, k, kb, mul_q, mul_k, num_warps=1, enable_fp_fusion=False
        )
    else:
        system, intra = result
    solved = None if result is None else prompt.solve(system, vb, kb)
    if solved is None:
        if strict:
            return None
        values = torch.linalg.solve_triangular(
            system, vb, upper=False, unitriangular=True
        )
        keys = torch.linalg.solve_triangular(
            system, kb, upper=False, unitriangular=True
        )
    else:
        values, keys = solved
    return q, k, keys, values, intra, cum


def _prepare(query, key, value, g, beta, initial_state, *, cum=None, strict=False):
    batch, tokens = query.shape[:2]
    device = query.device
    data = fused.prepare(query, key, value, g, beta, cum)
    if data is None:
        data = _separate(query, key, value, g, beta, cum, strict)
    if data is None:
        return None
    q, k, keys, values, intra, cum = data
    decay = cum[..., -1].exp()
    state = initial_state
    if state is None:
        state = torch.zeros((batch, 32, 128, 128), device=device, dtype=torch.float32)
    return q, k, keys, values, intra, decay, state, tokens


def _chunk(query, key, value, g, beta, initial_state):
    args = _prepare(query, key, value, g, beta, initial_state)
    if chunk_scan.eligible(*args):
        return chunk_scan.dispatch(*args)
    return _loop(*args)


def _loop(q, k, keys, values, intra, decay, state, tokens):
    batch, _, chunks, _, _ = q.shape
    kt = k.transpose(-1, -2)
    out = torch.empty((batch, tokens, 32, 128), device=q.device, dtype=torch.bfloat16)
    for i in range(chunks):
        corrected = values[:, :, i] - keys[:, :, i] @ state
        inter = q[:, :, i] @ state
        local = intra[:, :, i] @ corrected
        update = kt[:, :, i] @ corrected
        _read[(batch * 32 * 64,)](
            inter, local, out, tokens, i, num_warps=1, enable_fp_fusion=False
        )
        _state[(batch * 1024,)](
            state, update, decay, chunks, i, num_warps=4, enable_fp_fusion=False
        )
        state = update
    return out, state


def _heads(x, device, batch, tokens, heads):
    return (
        x.shape == (batch, tokens, heads, 128)
        and x.device == device
        and x.dtype == torch.bfloat16
        and not x.is_neg()
        and x.stride(2) == 128 * x.stride(-1)
        and (
            (tokens == 1 and x.stride(-1) == 1 and x.stride(1) < 2**30)
            or (x.stride(1) == 1 and tokens <= x.stride(-1) <= 65536)
            or (x.stride(1), x.stride(-1)) == (8192, 1)
        )
    )


def prefill(
    original,
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    *,
    _slot=None,
    **kwargs,
):
    device = query.device
    batch, tokens = query.shape[:2]
    if (
        use_qk_l2norm_in_kernel
        and chunk_size == 64
        and kwargs.get("cu_seqlens") is None
        and kwargs.get("seq_idx") is None
        and batch in BATCHES
        and 1 <= batch * tokens <= (32768 if batch == 1 else 8192)
        and supported(query)
        and _heads(query, device, batch, tokens, 16)
        and _heads(key, device, batch, tokens, 16)
        and _heads(value, device, batch, tokens, 32)
        and (tokens == 1 or query.stride(1) == key.stride(1) == value.stride(1))
        and query.stride(-1) == key.stride(-1) == value.stride(-1)
        and (
            batch == 1
            or (
                query.stride(0) == key.stride(0) == value.stride(0)
                and batch * query.stride(0) < 2**30
            )
        )
        and tensor(g, device, torch.float32, (batch, tokens, 32))
        and tensor(beta, device, torch.bfloat16, (batch, tokens, 32))
        and (
            initial_state is None
            or tensor(initial_state, device, torch.float32, (batch, 32, 128, 128))
        )
    ):
        if (
            initial_state is None
            and batch == 1
            and delta_prefix._active.get() is not None
        ):
            resumed = delta_prefix.run(_slot, query, key, value, g, beta)
            if resumed is not None:
                y, state = resumed
                return y, state if output_final_state else None
        y, state = _chunk(query, key, value, g, beta, initial_state)
        return y, state if output_final_state else None
    return original(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        **kwargs,
    )
