"""Single-launch Qwen4 inference for the pinned GB10 BF16 backend."""

from functools import lru_cache
from threading import Lock

import torch
import triton
import triton.language as tl

from .exact import _reference


@triton.jit
def _single(X, G, W, Table, Y):
    # One warp per row. The number of rows only changes the grid.
    col = tl.arange(0, 128)
    idx = tl.program_id(0) * 128 + col
    x = tl.load(X + idx).to(tl.float32)
    bits = tl.load(G + idx).to(tl.uint16, bitcast=True)
    sigmoid = tl.load(Table + bits.to(tl.int32))
    weight = tl.load(W + col).to(tl.float32)

    # ATen Reduce.cuh vectorizes 128 FP32 elements as 32 groups of four.
    # Specify the pairs explicitly so the compiler cannot choose a different
    # reduction tree. XOR broadcasts the same sum to every lane.
    even, odd = tl.split(tl.reshape(x * x, (32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    partial = ((a + b) + c) + d
    for i in tl.static_range(5):
        peer = tl.arange(0, 32) ^ (16 >> i)
        partial = partial + tl.gather(partial, peer, axis=0)
    inv = tl.rsqrt(partial * (1.0 / 128) + 1.0e-6)
    normalized = tl.reshape(tl.reshape(x, (32, 4)) * inv[:, None], (128,))
    rounded = normalized.to(tl.bfloat16).to(tl.float32)
    scaled = (weight * rounded).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + idx, scaled * sigmoid)


def _supported(device):
    return (
        str(torch.__version__) == "2.14.1+cu130"
        and torch.version.git_version == "5c4886908584029761b579af026dcfb627c84070"
        and triton.__version__ == "3.8.0"
        and torch.cuda.get_device_capability(device) == (12, 1)
        and torch.cuda.get_device_name(device) == "NVIDIA GB10"
    )


@torch.inference_mode()
def _prepare(device):
    if not _supported(device):
        return None
    # Index by the raw BF16 bits, including signed zeros and NaNs. No
    # approximation or interpolation. Keep FP32 until the final multiply.
    codes = torch.arange(65536, dtype=torch.int32, device=device)
    gate = codes.short().view(torch.bfloat16).reshape(512, 128)
    table = gate.float().sigmoid().flatten()
    # Once per device, catch backend drift before enabling this specialization.
    # No model tensors or RNG state are used. torch.equal also ensures the
    # table is ready before the plan is visible to other streams.
    x = ((codes % 251 - 125).float() * 1.0e-5).bfloat16().reshape_as(gate)
    weight = (x[0].float() * 1000).bfloat16()
    y = torch.empty_like(x)
    compiled = _single[(512,)](
        x, gate, weight, table, y, num_warps=1, enable_fp_fusion=False
    )
    expected = _reference(x, gate, weight, 1e-6, "sigmoid")
    if not torch.equal(y.view(torch.int16), expected.view(torch.int16)):
        return None
    return compiled, table


_plans = {}
_lock = Lock()


def _plan(device):
    if device not in _plans:
        if torch.cuda.is_current_stream_capturing():
            return None
        with _lock:
            if device not in _plans:
                _plans[device] = _prepare(device)
    return _plans[device]


@lru_cache(maxsize=64)
def _runner(compiled, rows):
    # CompiledKernel looks up the current stream at launch, not at cache fill.
    return compiled[(rows, 1, 1)]


def _launch(plan, x, gate, weight):
    compiled, table = plan
    y = torch.empty_like(x)
    _runner(compiled, x.numel() // 128)(x, gate, weight, table, y)
    return y


def rms_norm_gated_gb10(hidden_states, gate, weight, eps=1e-6, activation="sigmoid"):
    """Use one GB10 kernel on supported inputs, otherwise use eager once."""
    x = hidden_states
    if not x.ndim or x.shape != gate.shape or weight.shape != (x.shape[-1],):
        raise ValueError(
            "Expected x and gate of shape (..., D) and weight of shape (D,)"
        )
    if not (x.device == gate.device == weight.device):
        raise ValueError("All inputs must be on the same device")
    if activation not in ("sigmoid", "silu"):
        raise ValueError("Unsupported activation")
    if (
        x.is_cuda
        and x.shape[-1] == 128
        and 0 < x.numel() < 2**29
        and x.dtype == gate.dtype == weight.dtype == torch.bfloat16
        and activation == "sigmoid"
        and type(eps) is float
        and eps == 1e-6
        and not torch.is_autocast_enabled("cuda")
        and not (
            torch.is_grad_enabled()
            and (x.requires_grad or gate.requires_grad or weight.requires_grad)
        )
        and x.is_contiguous()
        and gate.is_contiguous()
        and weight.is_contiguous()
        and not (x.is_neg() or gate.is_neg() or weight.is_neg())
        and (x.data_ptr() | gate.data_ptr() | weight.data_ptr()) % 16 == 0
        and x.device.index == torch.cuda.current_device()
    ):
        plan = _plan(x.device)
        if plan is not None:
            return _launch(plan, x, gate, weight)
    return _reference(x, gate, weight, eps, activation)
