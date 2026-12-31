"""Gated DeltaNet kernels for Qwen4."""

import torch
import triton
import triton.language as tl

from .reductions import _columns, _contiguous_squares
from .runtime import BATCHES, supported, tensor


@triton.jit
def _fused(
    Q,
    K,
    V,
    Decay,
    Beta,
    State,
    Out,
    Next,
    Lookup,
    Keys,
    Sigmoid,
    C: tl.constexpr,
    BATCH: tl.constexpr,
    RAW: tl.constexpr,
):
    pid = tl.program_id(0)
    h = pid // (128 // C)
    row = tl.arange(0, 128)
    col = (pid % (128 // C)) * C + tl.arange(0, C)
    off = (h * 128 + row[:, None]) * 128 + col[None, :]
    prev = tl.load(State + off)
    if RAW:
        index = tl.load(Beta + h).to(tl.uint16, bitcast=True).to(tl.int32)
        beta = tl.load(Sigmoid + index).to(tl.float32)
        a = tl.load(Decay + h).to(tl.uint16, bitcast=True).to(tl.int32)
        key_index = tl.load(Keys + a)
        decay = tl.load(Lookup + key_index * 32 + h % 32)
    else:
        beta = tl.load(Beta + h).to(tl.float32)
        decay = tl.load(Decay + h)
    # In decode, Q/K/V are three views into one [batch,1,8192] tensor.
    if BATCH:
        base = (h // 32) * 8192
        local = h % 32
    else:
        base = 0
        local = h
    q = Q + base + (local // 2) * 128
    k = K + base + (local // 2) * 128
    qinv = tl.rsqrt(_contiguous_squares(q, 128, 32) + 1e-6)
    kinv = tl.rsqrt(_contiguous_squares(k, 128, 32) + 1e-6)
    query = (tl.load(q + row).to(tl.float32) * qinv) * 0.08838834764831845
    key = tl.load(k + row).to(tl.float32) * kinv
    v = tl.load(V + base + local * 128 + col).to(tl.float32)
    decayed = prev * decay
    read = _columns(decayed * key[:, None], C)
    delta = (v - read) * beta
    updated = decayed + key[:, None] * delta[None, :]
    tl.store(Next + off, updated)
    y = _columns(updated * query[:, None], C)
    tl.store(Out + h * 128 + col, y)


def _recurrent(query, key, value, g, beta, initial_state, *, coefficients=None):
    out = torch.empty_like(value, memory_format=torch.contiguous_format)
    state = torch.empty_like(initial_state)
    # In the full adapter, g and beta are the two raw projections. Each
    # tile looks up the verified decay and sigmoid. The standalone rule
    # instead receives g and beta from Transformers and computes exp(g).
    raw = coefficients is not None
    decay = g if raw else g.exp()
    _fused[(256 * query.size(0),)](
        query,
        key,
        value,
        decay,
        beta,
        initial_state,
        out,
        state,
        *(coefficients if raw else (None, None, None)),
        16,
        query.size(0) > 1,
        raw,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out, state


def recurrent(
    original,
    query,
    key,
    value,
    g,
    beta,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    device = query.device
    batch = query.size(0) if query.ndim == 4 else 0

    def valid(x, heads):
        return (
            x.device == device
            and x.shape == (batch, 1, heads, 128)
            and x.dtype == torch.bfloat16
            and not x.is_neg()
            and x.stride(2) == 128
            and x.stride(3) == 1
            and (batch == 1 or x.stride(0) == 8192)
        )

    if (
        use_qk_l2norm_in_kernel
        and output_final_state
        and kwargs.get("cu_seqlens") is None
        and kwargs.get("seq_idx") is None
        and supported(query)
        and batch in BATCHES
        and valid(query, 16)
        and valid(key, 16)
        and valid(value, 32)
        and tensor(g, device, torch.float32, (batch, 1, 32))
        and tensor(beta, device, torch.bfloat16, (batch, 1, 32))
        and tensor(initial_state, device, torch.float32, (batch, 32, 128, 128))
    ):
        return _recurrent(query, key, value, g, beta, initial_state)
    return original(
        query,
        key,
        value,
        g,
        beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        **kwargs,
    )
