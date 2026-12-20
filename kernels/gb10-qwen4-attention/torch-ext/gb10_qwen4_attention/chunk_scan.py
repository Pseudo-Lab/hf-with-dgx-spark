"""Sequential Gated DeltaNet chunks with a GPU-resident FP32 state.

Scope is the GB10, contiguous one-request scan, and the checked SGEMM
order. The forward and inverse decays and both triangular solves are
untouched. A CTA owns 16 (Triton) or 32 (Rust) value channels for one head. Every dot product
consumes the original K axis in order, with separate rounded epilogues.
"""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import triton
import triton.language as tl

from . import membership
from .checks import qualified
from .runtime import supported


@triton.jit
def _plus(a, b):
    # A normal addition here may be consumed as the incoming C operand of
    # a GEMM, even with contraction disabled, changing the dot product.
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        dtype=tl.float32,
        is_pure=True,
        pack=1,
        args=[a, b],
    )


@triton.jit
def _part(z, i: tl.constexpr, M: tl.constexpr, D: tl.constexpr, Z: tl.constexpr):
    if M == Z:
        return z
    else:
        a, b = tl.split(tl.permute(tl.reshape(z, (2, M // 2, D)), (1, 2, 0)))
        if i * Z < M // 2:
            return _part(a, i, M // 2, D, Z)
        else:
            return _part(b, i - M // (2 * Z), M // 2, D, Z)


@triton.jit(do_not_specialize=["chunks", "tokens"])
def _sweep(Q, K, A, V, G, F, S, Next, Out, tokens, chunks, D: tl.constexpr):
    head = tl.program_id(0) // (128 // D)
    col = (tl.program_id(0) % (128 // D)) * D + tl.arange(0, D)
    h = head % 32
    b = head // 32
    t = tl.arange(0, 64)
    k = tl.arange(0, 128)
    idx = (head * 128 + k[:, None]) * 128 + col[None, :]
    state = tl.load(S + idx)
    Z: tl.constexpr = 8
    for part in range(chunks):
        p = head * chunks + part
        pos = (p * 64 + t[:, None]) * 128
        # cuBLAS returns each triangular solve in column-major order.
        values = tl.load(V + (p * 128 + col[None, :]) * 64 + t[:, None])
        rate = tl.load(F + p)
        predicted = tl.full((64, D), 0.0, tl.float32)
        inter = tl.full((64, D), 0.0, tl.float32)
        for j in tl.static_range(128 // Z):
            at = j * Z + tl.arange(0, Z)
            keys = tl.load(A + (p * 128 + at[None, :]) * 64 + t[:, None])
            q = tl.load(Q + pos + at[None, :])
            x = _part(state, j, 128, D, Z)
            predicted = tl.dot(keys, x, predicted, input_precision="ieee")
            inter = tl.dot(q, x, inter, input_precision="ieee")
            # Limit live SGEMM fragments to this panel.
            tl.debug_barrier()
        # Match the signed-zero result of the two K=64 cuBLAS products.
        zero = tl.full((64, D), 0.0, tl.float32)
        corr = _plus(values, -predicted)
        local = tl.full((64, D), 0.0, tl.float32)
        delta = tl.full((128, D), 0.0, tl.float32)
        for j in tl.static_range(64 // Z):
            at = j * Z + tl.arange(0, Z)
            gram = tl.load(G + (p * 64 + t[:, None]) * 64 + at[None, :])
            key = tl.load(K + (p * 64 + at[:, None]) * 128 + k[None, :])
            v = _part(corr, j, 64, D, Z)
            local = tl.dot(gram, v, local, input_precision="ieee")
            delta = tl.dot(tl.trans(key), v, delta, input_precision="ieee")
            # Limit live SGEMM fragments to this panel.
            tl.debug_barrier()
        write = part * 64 + t[:, None]
        tl.store(
            Out + ((b * tokens + write) * 32 + h) * 128 + col[None, :],
            _plus(inter, _plus(local, zero)),
            mask=write < tokens,
        )
        state = _plus(state * rate, _plus(delta, tl.full((128, D), 0.0, tl.float32)))
    tl.store(Next + idx, state)


def scan(q, k, keys, values, intra, decay, state, tokens):
    chunks = q.shape[2]
    out = torch.empty((1, tokens, 32, 128), device=q.device, dtype=torch.bfloat16)
    final = torch.empty_like(state)
    _sweep[(256,)](
        q,
        k,
        keys,
        values,
        intra,
        decay,
        state,
        final,
        out,
        tokens,
        chunks,
        16,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out, final


def eligible(q, k, keys, values, intra, decay, state, tokens):
    # The padded intermediates are private to _chunk. A different output
    # layout of solve_triangular or SGEMM policy uses the original path.
    chunks = triton.cdiv(tokens, 64)
    expected = (1, 32, chunks, 64, 128)
    return (
        256 <= tokens <= 32768
        and q.shape == expected == k.shape == keys.shape == values.shape
        and intra.shape == (1, 32, chunks, 64, 64)
        and state.shape == (1, 32, 128, 128)
        and decay.shape == (1, 32, chunks)
        and all(
            t.dtype == torch.float32 and t.device == q.device and not t.is_neg()
            for t in (q, k, keys, values, intra, decay, state)
        )
        and all(t.is_contiguous() for t in (q, k, intra, decay, state))
        and all(t.transpose(-2, -1).is_contiguous() for t in (keys, values))
        and torch.get_float32_matmul_precision() == "highest"
        and not torch.are_deterministic_algorithms_enabled()
        and qualified("chunk_scan", q.device)
    )


_active = ContextVar("gb10_rust_scan", default=None)
_head_first = ContextVar("gb10_delta_head_first", default=False)


@contextmanager
def rust_scan(enabled=True, *, head_first=False):
    """Opt into CUDA Rust prefill scans in this scope.

    Enter before the first prefill or graph capture. Already captured graphs
    keep their selected implementation. The returned counter measures host
    launches (including captures, excluding replays). No activations are kept.

    With head_first=True, consecutive blocks handle separate heads and
    the first two dot products advance in groups of 32 ordered terms.
    """
    if type(enabled) is not bool or type(head_first) is not bool:
        raise TypeError("Pass booleans to rust_scan")
    if head_first and not enabled:
        raise ValueError("Head order requires the Rust scan")
    calls = Counter()
    mark = _active.set(calls if enabled else None)
    order = _head_first.set(head_first)
    try:
        yield calls
    finally:
        _head_first.reset(order)
        _active.reset(mark)


def _aligned(q, k, keys, values, intra, state):
    return all(t.data_ptr() % 16 == 0 for t in (q, k, keys, values, intra, state))


def _run(fn, q, k, keys, values, intra, decay, state, tokens):
    out = torch.empty(
        (q.shape[0], tokens, 32, 128), device=q.device, dtype=torch.bfloat16
    )
    final = torch.empty_like(state)
    membership._launch(
        fn,
        128,
        128,
        q,
        k,
        keys,
        values,
        intra,
        decay,
        state,
        final,
        out,
        rows=q.shape[0],
        control=tokens,
    )
    return out, final


def dispatch(q, k, keys, values, intra, decay, state, tokens):
    """Called only after eligible() checks private layouts, types and precision."""
    calls = _active.get()
    heads = _head_first.get()
    if calls is not None and (
        type(tokens) is int
        and supported(q)
        and _aligned(q, k, keys, values, intra, state)
        and qualified("rust_scan_heads" if heads else "rust_scan", q.device)
    ):
        fns = membership._loaded(q.device)
        if fns is not None:
            name = "delta_scan_heads" if heads else "delta_scan"
            result = _run(fns[name], q, k, keys, values, intra, decay, state, tokens)
            calls[name] += 1
            return result
    return scan(q, k, keys, values, intra, decay, state, tokens)


def check(device, gen, *, rust=False, head_first=False):
    def random(*shape):
        return torch.randn(
            1, 32, *shape, dtype=torch.float32, device=device, generator=gen
        )

    c = 5
    q, k = random(c, 64, 128), random(c, 64, 128) * 0.0625
    keys = random(c, 128, 64).transpose(-1, -2) * 0.0625
    values = random(c, 128, 64).transpose(-1, -2)
    intra = random(c, 64, 64)
    decay = random(c).sigmoid()
    state = random(128, 128)
    # Reserve two heads for the SGEMM epilogue. The last product is
    # -2^-152 (rounds to zero) or -2^-149 (the smallest subnormal).
    # With signed zero in the previous state, old * 0 + update also
    # checks the sign of the completed K=64 product.
    for h, power in ((30, -82), (31, -79)):
        for x in q, k, keys, values, intra, state, decay:
            x[:, h].zero_()
        for x in q, keys, intra:
            x[:, h, :, :, -1] = 2.0**-70
        k[:, h, :, -1, :] = 2.0**-70
        values[:, h, :, -1, :] = -(2.0**power)
        state[:, h, -1, :] = -(2.0**power)
    tokens = c * 64 - 13
    args = q, k, keys, values, intra, decay, state, tokens
    if rust:
        fns = membership._loaded(device)
        if fns is None:
            return False
        actual, final = _run(
            fns["delta_scan_heads" if head_first else "delta_scan"], *args
        )
    else:
        actual, final = scan(*args)
    out = []
    for i in range(c):
        corr = values[:, :, i] - keys[:, :, i] @ state
        out.append(q[:, :, i] @ state + intra[:, :, i] @ corr)
        state = state * decay[:, :, i, None, None] + k[:, :, i].transpose(-1, -2) @ corr
    ref = torch.cat(out, 2)[:, :, :tokens].transpose(1, 2).bfloat16()
    return torch.equal(actual.view(torch.int16), ref.view(torch.int16)) and torch.equal(
        final.view(torch.int32), state.view(torch.int32)
    )
