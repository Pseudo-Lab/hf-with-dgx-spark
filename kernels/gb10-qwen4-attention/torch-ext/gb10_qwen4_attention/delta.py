"""Gated DeltaNet kernels for Qwen4."""

import torch
import triton
import triton.language as tl

from .reductions import _columns, _contiguous_squares
from .runtime import supported, tensor


@triton.jit
def _fused(Q, K, V, Decay, Beta, State, Out, Next, C: tl.constexpr):
    pid = tl.program_id(0)
    h = pid // (128 // C)
    row = tl.arange(0, 128)
    col = (pid % (128 // C)) * C + tl.arange(0, C)
    off = (h * 128 + row[:, None]) * 128 + col[None, :]
    prev = tl.load(State + off)
    beta = tl.load(Beta + h).to(tl.float32)
    decay = tl.load(Decay + h)
    q = Q + (h // 2) * 128
    k = K + (h // 2) * 128
    qinv = tl.rsqrt(_contiguous_squares(q, 128, 32) + 1e-6)
    kinv = tl.rsqrt(_contiguous_squares(k, 128, 32) + 1e-6)
    query = (tl.load(q + row).to(tl.float32) * qinv) * 0.08838834764831845
    key = tl.load(k + row).to(tl.float32) * kinv
    v = tl.load(V + h * 128 + col).to(tl.float32)
    decayed = prev * decay
    read = _columns(decayed * key[:, None], C)
    delta = (v - read) * beta
    updated = decayed + key[:, None] * delta[None, :]
    tl.store(Next + off, updated)
    y = _columns(updated * query[:, None], C)
    tl.store(Out + h * 128 + col, y)


def _recurrent(query, key, value, g, beta, initial_state):
    out = torch.empty_like(value)
    state = torch.empty_like(initial_state)
    # Keep the exact ATen exponential. This is the only computation of
    # these 32 decay coefficients, not a second pass over the states.
    decay = g.exp()
    _fused[(256,)](
        query,
        key,
        value,
        decay,
        beta,
        initial_state,
        out,
        state,
        16,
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
    if (
        use_qk_l2norm_in_kernel
        and output_final_state
        and kwargs.get("cu_seqlens") is None
        and kwargs.get("seq_idx") is None
        and supported(query)
        and tensor(query, device, torch.bfloat16, (1, 1, 16, 128))
        and tensor(key, device, torch.bfloat16, (1, 1, 16, 128))
        and tensor(value, device, torch.bfloat16, (1, 1, 32, 128))
        and tensor(g, device, torch.float32, (1, 1, 32))
        and tensor(beta, device, torch.bfloat16, (1, 1, 32))
        and tensor(initial_state, device, torch.float32, (1, 32, 128, 128))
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
