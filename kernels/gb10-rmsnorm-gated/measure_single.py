"""Offline arithmetic sweeps and synchronized operator timings for RMSNormGatedGB10."""

import json
import time
from unittest.mock import patch

import kernels
import torch
import triton
import triton.language as tl

import measure_exact as m


@triton.jit
def _inv(X, Y):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    tl.store(Y + i, tl.rsqrt(tl.load(X + i)))


def inverse_sweep():
    # Positive IEEE-754 encodings are ordered. Include +infinity from overflow.
    first = torch.tensor(1e-6, dtype=torch.float32).view(torch.int32).item()
    stop = 0x7F800001
    errors = torch.zeros((), device="cuda", dtype=torch.int64)
    for base in range(first, stop, 2**23):
        n = min(2**23, stop - base)
        blocks = triton.cdiv(n, 256)
        x = torch.arange(
            base, base + blocks * 256, device="cuda", dtype=torch.int32
        ).view(torch.float32)
        y = torch.empty_like(x)
        compiled = _inv[(blocks,)](x, y, enable_fp_fusion=False)
        errors += torch.count_nonzero(
            y[:n].view(torch.int32) != torch.rsqrt(x)[:n].view(torch.int32)
        )
    if "rsqrt.approx.ftz.f32" not in compiled.asm["ptx"]:
        raise RuntimeError("Inspect the changed reciprocal square root implementation")
    return {"inputs": stop - first, "mismatches": errors.item()}


@triton.jit
def _products(A, B, Table, Weighted, Gated):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    a = tl.load(A + i // 65536).to(tl.float32)
    b = tl.load(B + i % 65536)
    sig = tl.load(Table + b.to(tl.uint16, bitcast=True).to(tl.int32))
    tl.store(Weighted + i, (a * b.to(tl.float32)).to(tl.bfloat16))
    tl.store(Gated + i, a * sig)


def product_sweep(table):
    # Independently exercise both rounded products over every pair, in tiles.
    patterns = (
        torch.arange(65536, device="cuda", dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
    )
    sig = torch.sigmoid(patterns.float())
    diff = torch.count_nonzero(sig.view(torch.int32) != table.view(torch.int32))
    errors = torch.zeros(2, device="cuda", dtype=torch.int64)
    weighted = torch.empty((128, 65536), device="cuda", dtype=torch.bfloat16)
    gated = torch.empty_like(weighted)
    for a in patterns.split(128):
        _products[(weighted.numel() // 256,)](
            a, patterns, table, weighted, gated, enable_fp_fusion=False
        )
        for index, (actual, expected) in enumerate(
            (
                (weighted, a[:, None] * patterns),
                (gated, (a[:, None] * sig).bfloat16()),
            )
        ):
            errors[index] += torch.count_nonzero(
                actual.view(torch.int16) != expected.view(torch.int16)
            )
    return {
        "table": {"inputs": 65536, "mismatches": diff.item()},
        "weighted": {"inputs": 2**32, "mismatches": errors[0].item()},
        "gated": {"inputs": 2**32, "mismatches": errors[1].item()},
    }


@torch.inference_mode()
def main():
    package = kernels.get_local_kernel(m.BUILD)
    api = package.single
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.synchronize()
    start = time.perf_counter()
    plan = api._plan(device)
    elapsed = time.perf_counter() - start
    if plan is None:
        raise RuntimeError("No optimized plan")
    compiled, table = plan
    ptx = compiled.asm["ptx"]
    if (
        "rsqrt.approx.ftz.f32" not in ptx
        or "fma." in ptx
        or ptx.count("shfl.sync.") != 5
    ):
        raise RuntimeError("Revalidate the changed specialization")
    sweeps = {"rsqrt": inverse_sweep(), **product_sweep(table)}
    with (
        patch.object(api, "_reference", side_effect=AssertionError("Used eager")),
        patch.object(api, "_launch", wraps=api._launch) as launches,
    ):
        stress = m.stress(
            package, candidate=api.rms_norm_gated_gb10, dtypes=(torch.bfloat16,)
        )
        stress["launches"] = launches.call_count
    if launches.call_count != len(stress["rows"]) * len(stress["results"]):
        raise RuntimeError("Missing launches")
    times = m.latency(extra=(("single", "RMSNormGatedGB10"),))
    data = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "provenance": json.loads((m.BUILD / "torch-cuda/metadata.json").read_bytes())[
            "provenance"
        ],
        "prepare_ms": 1000 * elapsed,
        "table_bytes": table.nbytes,
        "ptx": {
            "shuffles": ptx.count("shfl.sync."),
            "rsqrt": "rsqrt.approx.ftz.f32",
            "fmas": ptx.count("fma."),
        },
        "sweeps": sweeps,
        "stress": stress,
        "latency": times,
    }
    print(json.dumps(data, indent=2))
    if any(r["mismatches"] for r in (*sweeps.values(), *stress["results"])) or any(
        r["mismatches"]["single"] for r in times["results"]
    ):
        raise RuntimeError("Bit mismatch")


if __name__ == "__main__":
    main()
