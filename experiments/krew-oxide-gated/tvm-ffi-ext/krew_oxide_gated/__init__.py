"""Qwen4's 128-channel gate on a single GB10, with no eager runtime fallback."""

from threading import Lock

import torch
import tvm_ffi

from ._ops import ops

__all__ = ["prepare", "rms_norm_gated_gb10"]
_TABLES = {}
_LOCK = Lock()


def _launch(x, gate, weight, table):
    out = torch.empty_like(x)
    with tvm_ffi.use_torch_stream():
        ops.norm_gated(
            tvm_ffi.from_dlpack(x.view(torch.int64)),
            tvm_ffi.from_dlpack(gate.view(torch.int64)),
            tvm_ffi.from_dlpack(weight.view(torch.int64)),
            tvm_ffi.from_dlpack(table),
            tvm_ffi.from_dlpack(out.view(torch.int64)),
        )
    return out


def _supported(device):
    return (
        str(torch.__version__) == "2.14.1+cu130"
        and torch.version.git_version == "5c4886908584029761b579af026dcfb627c84070"
        and torch.cuda.get_device_capability(device) == (12, 1)
        and torch.cuda.get_device_name(device) == "NVIDIA GB10"
    )


@torch.inference_mode()
def prepare():
    """Once per device. Exercise every possible BF16 gate before capture."""
    device = torch.device("cuda", torch.cuda.current_device())
    if device in _TABLES:
        return
    if torch.cuda.is_current_stream_capturing() or not _supported(device):
        raise RuntimeError("Prepare on the pinned GB10 runtime before graph capture")
    if torch.is_autocast_enabled("cuda"):
        raise ValueError("Prepare outside autocast")
    with _LOCK:
        if device in _TABLES:
            return
        codes = torch.arange(65536, dtype=torch.int32, device=device)
        gate = codes.short().view(torch.bfloat16).view(-1, 128)
        x = ((codes % 251 - 125).float() * 1e-5).bfloat16().view_as(gate)
        weight = (x[0].float() * 1000).bfloat16()
        table = gate.float().sigmoid().flatten()
        out = _launch(x, gate, weight, table)
        norm = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        scaled = weight * (x.float() * norm).bfloat16()
        expected = (scaled * gate.float().sigmoid()).bfloat16()
        if not torch.equal(out.view(torch.int16), expected.view(torch.int16)):
            raise RuntimeError("The gated RMSNorm kernel changed BF16 output bits")
        _TABLES[device] = table


def rms_norm_gated_gb10(hidden_states, gate, weight, eps=1e-6, activation="sigmoid"):
    """Infer on contiguous BF16 inputs. Each row comprises a full warp."""
    x = hidden_states
    if not (
        x.is_cuda
        and x.device.index == torch.cuda.current_device()
        and x.ndim
        and x.shape[-1] == 128
        and x.shape == gate.shape
        and weight.shape == (128,)
        and 0 < x.numel() < 2**29
        and type(eps) is float
        and eps == 1e-6
        and activation == "sigmoid"
        and not torch.is_autocast_enabled("cuda")
        and all(
            t.device == x.device
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            and not t.is_neg()
            and t.data_ptr() % 8 == 0
            and t.stride(-1) == 1
            and all(k % 4 == 0 for k in t.stride()[:-1])
            and not (t.requires_grad and torch.is_grad_enabled())
            for t in (x, gate, weight)
        )
    ):
        raise ValueError(
            "Expected aligned contiguous GB10 BF16 inference data with D=128, epsilon 1e-6 and sigmoid"
        )
    if x.device not in _TABLES:
        prepare()
    return _launch(x, gate, weight, _TABLES[x.device])
