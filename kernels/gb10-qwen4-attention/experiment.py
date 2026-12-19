"""Shared setup for the two offline Qwen4 experiments."""

import json
import platform
import subprocess
import sys
from functools import cache
from importlib.metadata import version
from pathlib import Path

import kernels
import torch
import triton

ROOT = Path(__file__).resolve().parent
RMS = ROOT.parent / "gb10-rmsnorm-gated"
BASE = ROOT.parents[1] / "reports/qwen4-gb10/gb10-01"
sys.path.insert(0, str(RMS))

from check_qwen4 import MODEL, REVISION


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def check_build(root):
    target = root / "build/torch-cuda"
    src = root / "torch-ext" / root.name.replace("-", "_")
    files = [*src.glob("*.py"), *src.glob("*.ptx")]
    if not files or any(
        (target / f.name).read_bytes() != f.read_bytes() for f in files
    ):
        raise RuntimeError(f"Rebuild {root.name} before measuring")
    return json.loads((target / "metadata.json").read_text())["provenance"]


@cache
def kernel():
    check_build(ROOT)
    return kernels.get_local_kernel(ROOT / "build")


def environment():
    return {
        "model": MODEL,
        "revision": REVISION,
        "seed": 741,
        "kernel": check_build(ROOT),
        "git": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0),
        "sm": list(torch.cuda.get_device_capability(0)),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).splitlines()[0],
        "torch": str(torch.__version__),
        "torch_git": torch.version.git_version,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        **{
            name: version(name)
            for name in ("kernels", "transformers", "nvidia-cublas", "safetensors")
        },
    }


def setup(folder):
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(741)
    api = kernel().integration
    if not api.supported(torch.empty(0, device="cuda")):
        raise RuntimeError("Unsupported GB10 environment")
    if not api.experts._backend():
        raise RuntimeError("Expected cuBLAS default BF16 batched_mm")
    for name in ("sdpa", "experts", "shared"):
        if not api.experts.qualified(name, torch.device("cuda", 0)):
            raise RuntimeError(f"{name} backend bit check failed")
    return api


def as_bits(value):
    dtype = {torch.float32: torch.int32, torch.bfloat16: torch.int16}
    return value.view(dtype.get(value.dtype, value.dtype))


def differences(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise RuntimeError(
            f"Mismatched output signature {a.shape} {b.shape} {a.dtype} {b.dtype}"
        )
    return torch.count_nonzero(as_bits(a) != as_bits(b))
