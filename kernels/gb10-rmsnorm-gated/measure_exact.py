"""Standalone bit tests and operator timings without downloading a model."""

import copy
import json
import statistics
from functools import partial
from pathlib import Path
from unittest.mock import patch

import kernels
import torch
import triton
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNormGated

from measure import CALLS, REPEATS, WARMUP, timed

BUILD = Path(__file__).resolve().parent / "build"


def bit_differences(a, b):
    return torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item()


def stress(package, *, candidate=None, dtypes=(torch.bfloat16, torch.float16)):
    torch.manual_seed(110)
    report = []
    sizes = (1, 32, 128, 255, 256, 257, 32768, 131072)
    for dtype in dtypes:
        layer = Qwen4MoeTextRMSNormGated(128, activation="sigmoid").cuda().to(dtype)
        for case in ("small", "scaled", "wide_gate", "mixed_exponents", "finite_bits"):
            differences = elements = 0
            for n in sizes:
                x = torch.randn((n, 128), device="cuda", dtype=dtype) * 0.002
                g = torch.randn_like(x) * 0.2
                layer.weight.copy_(torch.randn_like(x[0]))
                if case == "scaled":
                    x *= 100
                elif case == "wide_gate":
                    g *= 200
                elif case == "mixed_exponents":
                    x = 2 ** torch.randint(-12, 9, x.shape, device=x.device).to(
                        dtype
                    ) * torch.randn_like(x)
                elif case == "finite_bits":
                    bits = torch.randint(
                        -32768, 32768, x.shape, device=x.device, dtype=torch.int16
                    )
                    v = bits.view(dtype)
                    x = torch.where(v.isfinite(), v, 0.0)
                expected = layer(x, g)
                actual = (
                    package.rms_norm_gated_exact(x, g, layer.weight, checked=False)
                    if candidate is None
                    else candidate(x, g, layer.weight)
                )
                differences += bit_differences(expected, actual)
                elements += x.numel()
            report.append(
                {
                    "dtype": str(dtype),
                    "case": case,
                    "elements": elements,
                    "mismatches": differences,
                }
            )
    return {"seed": 110, "rows": sizes, "results": report}


def latency(*, extra=()):
    torch.manual_seed(42)
    base = Qwen4MoeTextRMSNormGated(128, activation="sigmoid").eval().cuda().bfloat16()
    layers = {"eager": base}
    for key, name in (
        ("legacy", "RMSNormGated"),
        ("ordered", "RMSNormGatedOrdered"),
        ("checked", "RMSNormGatedExact"),
        *extra,
    ):
        layer = copy.deepcopy(base)
        repo = kernels.LocalLayerRepository(BUILD, layer_name=name)
        with kernels.use_kernel_mapping({"RMSNormGated": {"cuda": repo}}):
            kernels.kernelize(layer, mode=kernels.Mode.INFERENCE, use_fallback=False)
        layers[key] = layer
    results = []
    for tokens in (1, 64, 256, 1024):
        x = torch.randn(tokens * 32, 128, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn_like(x)
        fns = {k: partial(layer, x, gate) for k, layer in layers.items()}
        ref = base(x, gate)
        differences = {k: bit_differences(ref, fn()) for k, fn in fns.items()}
        for fn in fns.values():
            for _ in range(WARMUP):
                fn()
        order = list(fns)
        samples = {k: [] for k in order}
        for _ in range(REPEATS):
            for k in order:
                samples[k].append(timed(fns[k]))
            order = order[1:] + order[:1]
        results.append(
            {
                "tokens": tokens,
                "mismatches": differences,
                "median_us": {k: statistics.median(v) for k, v in samples.items()},
                "samples_us": samples,
            }
        )
    return {
        "seed": 42,
        "calls": CALLS,
        "warmup": WARMUP,
        "repeats": REPEATS,
        "results": results,
    }


@torch.inference_mode()
def main():
    package = kernels.get_local_kernel(BUILD)
    jit = package.exact._exact_rms
    with patch.object(jit, "run", wraps=jit.run) as launch:
        checks = stress(package)
    checks["launches"] = launch.call_count
    if launch.call_count != len(checks["rows"]) * len(checks["results"]):
        raise RuntimeError("Stress cases did not all use Triton")
    times = latency()
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "triton": triton.__version__,
                "provenance": json.loads(
                    (BUILD / "torch-cuda/metadata.json").read_bytes()
                )["provenance"],
                "stress": checks,
                "latency": times,
            },
            indent=2,
        )
    )
    if any(r["mismatches"] for r in checks["results"]) or any(
        r["mismatches"][m] for m in ("ordered", "checked") for r in times["results"]
    ):
        raise RuntimeError("Bit mismatch detected")


if __name__ == "__main__":
    main()
