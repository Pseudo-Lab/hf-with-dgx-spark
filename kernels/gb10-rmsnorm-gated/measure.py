"""Run from this directory. Writes JSON to stdout and progress to stderr."""

import copy
import json
import platform
import statistics
import subprocess
import sys
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import kernels
import torch
import transformers
import triton
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNormGated

ROOT = Path(__file__).resolve().parent
WARMUP, REPEATS, CALLS = 30, 21, 50


def timed(fn):
    torch.cuda.synchronize()
    start = perf_counter_ns()
    for _ in range(CALLS):
        fn()
    torch.cuda.synchronize()
    return round((perf_counter_ns() - start) / (1000 * CALLS), 4)


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor) != (12, 1):
        raise RuntimeError("This benchmark is for compute capability 12.1")
    repo = kernels.LocalLayerRepository(ROOT / "build", layer_name="RMSNormGated")
    report = {
        "gpu": device.name,
        "sm": f"{device.major}.{device.minor}",
        "arch": platform.machine(),
        "driver": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
                "-i",
                "0",
            ],
            text=True,
        ).strip(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "transformers": transformers.__version__,
        "kernels": kernels.__version__,
        "provenance": json.loads((ROOT / "build/torch-cuda/metadata.json").read_text())[
            "provenance"
        ],
        "git": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "seed": 42,
        "warmup": WARMUP,
        "repeats": REPEATS,
        "calls": CALLS,
        "batch": 1,
        "dtype": "bfloat16",
        "cases": [],
    }
    layer = Qwen4MoeTextRMSNormGated(128, activation="sigmoid").eval().cuda().bfloat16()
    fused = copy.deepcopy(layer)
    with kernels.use_kernel_mapping({"RMSNormGated": {"cuda": repo}}):
        kernels.kernelize(fused, mode=kernels.Mode.INFERENCE, use_fallback=False)
    if fused.forward.__func__ is layer.forward.__func__:
        raise RuntimeError("Expected a kernelized RMSNormGated layer")
    compiled = torch.compile(layer, fullgraph=True, dynamic=False)
    for tokens in (1, 64, 256, 1024):
        x = torch.randn(tokens * 32, 128, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn_like(x)
        fns = {
            "eager": partial(layer, x, gate),
            "inductor": partial(compiled, x, gate),
            "triton": partial(fused, x, gate),
        }
        ref = fns["eager"]()
        errors = {}
        for name, fn in fns.items():
            actual = fn()
            torch.testing.assert_close(actual, ref, rtol=0.016, atol=1e-5)
            errors[name] = (actual - ref).abs().max().item()
            for _ in range(WARMUP):
                fn()

        # Rotate the order to spread clock and temperature changes across paths.
        samples = {name: [] for name in fns}
        order = list(fns)
        for _ in range(REPEATS):
            for name in order:
                samples[name].append(timed(fns[name]))
            order = order[1:] + order[:1]

        medians = {name: statistics.median(times) for name, times in samples.items()}
        print(tokens, medians, errors, file=sys.stderr)
        report["cases"].append(
            {
                "tokens": tokens,
                "shape": list(x.shape),
                "max_abs": errors,
                "median_us": medians,
                "samples_us": samples,
            }
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
