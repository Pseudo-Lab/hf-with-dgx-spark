"""Change only launch shared-memory reservation and compare identical device code."""
import argparse
import functools
import gc
import random
import statistics
import hashlib
import importlib
import json
import subprocess
import tempfile
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

import torch

from hf_bundle import load_hf


def candidate(forward, q, k, v, tile):
    return forward(q, k, v, tile_mn=tile, softcap=0.0)[0]


def timed(fn, count):
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(count):
        result = fn()
        del result
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / count


def memory(fn):
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    rbase = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    output = fn()
    torch.cuda.synchronize()
    result = {"allocated_base_bytes": base,
              "allocated_delta_bytes": torch.cuda.max_memory_allocated() - base,
              "reserved_delta_bytes": torch.cuda.max_memory_reserved() - rbase}
    del output
    return result


def summarize(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values),
            "runs": values}


def benchmark_case(name, shape, strides, methods, seed, profile):
    print(f"{name} {list(methods)}", flush=True)
    reference_name = next(iter(methods))
    baseline = methods[reference_name]().clone()
    torch.cuda.synchronize()
    results = {}
    for label, fn in methods.items():
        try:
            assert baseline.isfinite().all().item()
            output = fn()
            torch.cuda.synchronize()
            assert output.shape == baseline.shape and output.dtype == baseline.dtype
            assert output.isfinite().all().item(), "non-finite output"
            ref, test = baseline.float(), output.float()
            rel = ((ref - test).norm() / ref.norm().clamp_min(1e-12)).item()
            max_abs = (ref - test).abs().max().item()
            limit = 0.015 if name.startswith("attn") else 0.01
            del output, ref, test
            assert rel <= limit, f"relative L2 {rel:.5g} > {limit}"
            for _ in range(3):
                fn()
            rough = timed(fn, 2)
            results[label] = {"status": "ok", "relative_l2": rel, "max_abs": max_abs,
                              "count": min(30, max(2, int(160 / max(rough, 0.01)))),
                              "samples": []}
        except Exception as exc:
            results[label] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:2200]}
        print(label, results[label]["status"], results[label].get("error", "")[:220], flush=True)
    del baseline
    active = [label for label, result in results.items() if result["status"] == "ok"]
    random.Random(seed).shuffle(active)
    for run in range(7):
        order = active if run % 2 == 0 else active[::-1]
        for label in order:
            result = results[label]
            if result["status"] == "ok":
                try:
                    result["samples"].append(timed(methods[label], result["count"]))
                except Exception as exc:
                    result.update(status="failed", error=f"timing: {exc}"[:2200])
    for label in active:
        result = results[label]
        if result["status"] != "ok":
            continue
        result["ms"] = summarize(result.pop("samples"))
        try:
            result["memory"] = memory(methods[label])
        except Exception as exc:
            result["memory_error"] = f"{type(exc).__name__}: {exc}"[:2200]
    if profile and active:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profiler:
            for label in active:
                with torch.profiler.record_function(f"backend::{label}"):
                    methods[label]()
                    torch.cuda.synchronize()
        profiler.export_chrome_trace(str(profile))
    return {"shape": list(shape), "strides": strides, "methods": results}


def forward_with_cache(original):
    symbols = dict(original.__globals__)
    forward = FunctionType(original.__code__, symbols, argdefs=original.__defaults__)
    forward.__kwdefaults__ = original.__kwdefaults__
    forward.compile_cache = {}
    symbols["_flash_attn_fwd"] = forward
    return forward


def cuda_resources(compiled, shared_bytes):
    from cutlass.base_dsl.runtime import cuda as helper

    cuda = helper.cuda
    check = helper.checkCudaErrors
    (symbol,) = compiled.kernel_info
    cubin = compiled.__cubin__
    assert isinstance(cubin, bytes)
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "code.cubin"
        path.write_bytes(cubin)
        disassembly = subprocess.check_output(["cuobjdump", "--dump-sass", str(path)], text=True)
    instructions = [line.strip() for line in disassembly.splitlines() if line.lstrip().startswith("/*")]
    assert len(instructions) > 100
    signature = hashlib.sha256("\n".join(instructions).encode()).hexdigest()

    library = helper.load_library_data(cubin)
    function = helper.get_function_from_kernel(helper.get_library_kernel(library, symbol))
    attr = cuda.CUfunction_attribute
    check(cuda.cuFuncSetAttribute(function, attr.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_bytes))
    info = {
        "sass_sha256": signature,
        "sass_lines": len(instructions),
        "static_shared_bytes": check(cuda.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function)),
        "dynamic_shared_bytes": shared_bytes,
        "registers_per_thread": check(cuda.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, function)),
        "max_resident_blocks_per_sm": check(
            cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(function, 128, shared_bytes)
        ),
    }
    helper.unload_library(library)
    return info


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stock = load_hf()
    interface = importlib.import_module(stock.flash_attn_func.__module__)
    from cutlass.cutlass_dsl.cutlass import KernelLauncher

    seed = 20261207
    torch.manual_seed(seed)
    original = interface._flash_attn_fwd
    launch = KernelLauncher.launch
    compile_kernel = interface.cute.compile

    def retain_cubin(*args, **kwargs):
        kwargs["options"] += " --keep-cubin"
        return compile_kernel(*args, **kwargs)

    all_results = {"torch": torch.__version__, "cuda": torch.version.cuda, "seed": seed, "cases": {}}
    for kv_len, tuned_tile in ((512, (64, 64)), (6032, (128, 32)), (27144, (128, 32))):
        q, k, v = (torch.randn((1, seq, 12, 128), device="cuda", dtype=torch.bfloat16)
                   for seq in (6032, kv_len, kv_len))
        resources, methods = {}, {}
        for label, tile, extra_bytes in (("stock", (128, 64), 0), ("tuned", tuned_tile, 0),
                                         ("tuned-padded", tuned_tile, 16384)):
            forward = forward_with_cache(original)
            fn = functools.partial(candidate, forward, q, k, v, tile)
            launches = []

            def pad(self, *args, **kwargs):
                launches.append(int(kwargs["smem"]))
                kwargs["smem"] += extra_bytes
                return launch(self, *args, **kwargs)

            with patch.object(interface.cute, "compile", retain_cubin), patch.object(KernelLauncher, "launch", pad):
                fn()
            torch.cuda.synchronize()
            assert len(launches) == 1, launches
            (compiled,) = forward.compile_cache.values()
            resources[label] = cuda_resources(compiled, launches[0] + extra_bytes)
            methods[label] = fn

        a, b = (resources[k] for k in ("tuned", "tuned-padded"))
        assert a["sass_sha256"] == b["sass_sha256"], (a, b)
        assert a["registers_per_thread"] == b["registers_per_thread"], (a, b)
        assert a["max_resident_blocks_per_sm"] == 2 and b["max_resident_blocks_per_sm"] == 1, (a, b)
        assert torch.equal(methods["tuned"](), methods["tuned-padded"]())
        case = f"attn-6032-{kv_len}"
        data = benchmark_case(case, q.shape, {"q": q.stride(), "k": k.stride()}, methods, seed,
                              args.output.with_suffix(f".{kv_len}.trace.json"))
        data["resources"] = resources
        data["tuned_tile"] = tuned_tile
        all_results["cases"][case] = data
        args.output.write_text(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
