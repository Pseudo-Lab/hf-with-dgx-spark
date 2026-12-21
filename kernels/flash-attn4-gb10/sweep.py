"""Measure one GB10 forward benchmark seed in one process and compile mode."""

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

import torch

from hf_bundle import load_hf


TILES = [(m, n) for m in (64, 128) for n in (32, 64, 128)]
MODES = ("eager", "default", "reduce-overhead", "max-autotune")
SHARED_LIMIT = 99 * 1024
DAO_COMMIT = "a135446e42dc6af8c8e9047d55ec7632dc09dfe9"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(path, doc):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(doc, allow_nan=False))
    temp.replace(path)


def ceil_to(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def shared_bytes(dq, dv, tile):
    # Match the padded, single-stage Q/K/V allocations and the aliased output.
    m, n = tile
    q_row, v_row = 2 * ceil_to(dq, 16), 2 * ceil_to(dv, 16)
    qkv = sum(ceil_to(size, 1024) for size in (m * q_row, n * q_row, n * v_row))
    return max(qkv, m * v_row)


def policy_tiles(dq, dv, causal):
    hf = (128, 64 if dq > 64 else 128)
    if dq != dv or dq > 256:
        return hf, hf
    if dq > 64:
        return hf, (64, 64)
    return hf, (64, 128) if causal else (128, 64)


def setup_methods(mode):
    dao_checkout = Path(os.environ["DAO_SRC"]).resolve()
    stock = load_hf()
    dao = importlib.import_module("flash_attn.cute.interface")
    if not Path(dao.__file__).resolve().is_relative_to(dao_checkout):
        raise RuntimeError(f"Unexpected Dao source: {dao.__file__}")
    revision = subprocess.check_output(["git", "-C", dao_checkout, "rev-parse", "HEAD"], text=True).strip()
    if revision != DAO_COMMIT:
        raise RuntimeError(f"Unexpected Dao revision: {revision}")
    interface = importlib.import_module(stock.flash_attn_func.__module__)

    def public(module):
        def run(q, k, v, causal, return_lse):
            return module.flash_attn_func(q, k, v, causal=causal, return_lse=return_lse)[:2]
        return run

    def fixed(tile):
        def run(q, k, v, causal, return_lse):
            return interface._flash_attn_fwd(
                q, k, v, causal=causal, tile_mn=tile, softcap=0.0, return_lse=return_lse
            )[:2]
        return run

    raw = {f"tile_{m}x{n}": fixed((m, n)) for m, n in TILES}
    raw.update(hf_stock=public(stock), dao_full=public(dao))
    raw["aa_tile_64x64"] = raw["tile_64x64"]

    def timed_function(name, run):
        def invoke(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
            return run(q, k, v, causal, False)[0]

        if mode == "eager":
            return invoke

        # Compile the actual caller; the precompiled FA4 kernel remains an opaque operation.
        op = torch.library.custom_op(f"range_sweep::{name}", invoke, mutates_args=(), device_types="cuda")

        @op.register_fake
        def fake(q, k, v, causal):
            return torch.empty((*q.shape[:-1], v.shape[-1]), dtype=q.dtype, device=q.device)

        def call(q, k, v, causal):
            return op(q, k, v, causal)

        return torch.compile(call, mode=mode, fullgraph=True)

    if mode != "eager":
        # Preserve the repaired ten-specialization budget across the shared wrapper.
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 10)
    timed = {name: timed_function(name, run) for name, run in raw.items()}
    provenance = {}
    for name, module in (("hf_stock", interface), ("dao_full", dao)):
        path = Path(module.__file__).absolute()
        provenance[name] = {"path": str(path), "sha256": digest(path)}
    provenance["dao_full"]["commit"] = DAO_COMMIT
    return raw, timed, provenance


def event_us(fn, count):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(count):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / count


def make_reference(case, seed):
    b, nq, nk, hq, hk, dq, dv = case["shape"]
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[case["dtype"]]
    causal = case["mask"] == "causal"
    torch.manual_seed(seed)

    def tensor(length, heads, width):
        if case["layout"] == "bhsd":
            return torch.randn(b, heads, length, width, dtype=dtype, device="cuda").transpose(1, 2)
        return torch.randn(b, length, heads, width, dtype=dtype, device="cuda")

    q = tensor(nq, hq, dq)
    k = tensor(case["kv_storage_length"], hk, dq)[:, :nk]
    v = tensor(case["kv_storage_length"], hk, dv)[:, :nk]
    rng = random.Random(seed)
    query_indices = {0, nq // 2, nq - 1, rng.randrange(nq)}
    query_indices.update(i for i in (31, 32, 63, 64, 127, 128) if i < nq)
    batches = torch.tensor(sorted({0, b // 2, b - 1}), device="cuda")
    queries = torch.tensor(sorted(query_indices), device="cuda")
    heads = torch.tensor(sorted({0, hq // 2, hq - 1}), device="cuda")
    q_ref = q[batches][:, queries][:, :, heads].double().transpose(1, 2)
    k_ref = k[batches][:, :, heads // (hq // hk)].double().transpose(1, 2)
    v_ref = v[batches][:, :, heads // (hq // hk)].double().transpose(1, 2)
    scores = (q_ref @ k_ref.transpose(-1, -2)) * dq ** -0.5
    if causal:
        scores.masked_fill_(torch.arange(nk, device="cuda")[None, :] > queries[:, None] + nk - nq, -torch.inf)
    output = (torch.nan_to_num(scores.softmax(-1), nan=0.0) @ v_ref).transpose(1, 2)
    return (q, k, v, causal), (batches, queries, heads, output, scores.logsumexp(-1))


def reference_errors(output, lse, reference, dtype):
    batches, queries, heads, want, want_lse = reference
    sample = output[batches][:, queries][:, :, heads].double()
    relative = ((sample - want).norm() / want.norm().clamp_min(1e-12)).item()
    lse_error = None
    lse_valid = True
    if lse is not None:
        actual_lse = lse[batches][:, heads][:, :, queries].double()
        finite = torch.isfinite(want_lse)
        lse_error = (actual_lse[finite] - want_lse[finite]).abs().max().item() if finite.any() else 0.0
        lse_valid = lse_error < 0.03 and torch.equal(torch.isneginf(actual_lse), torch.isneginf(want_lse))
    limit = 0.008 if dtype == "bf16" else 0.001
    if not (torch.isfinite(output).all().item() and relative < limit and lse_valid):
        raise ValueError(f"FP64 reference mismatch: relative L2={relative}, max LSE error={lse_error}")
    return relative, lse_error


def poisoned_cuda(exc):
    message = str(exc).lower()
    return any(fragment in message for fragment in ("illegal memory access", "device-side assert", "unspecified launch failure"))


def failure(exc, stage):
    return {"status": "error", "stage": stage, "error": f"{type(exc).__name__}: {exc}"[:1600]}


def measure(case, mode, seed, windows, raw, timed, correctness_only=False):
    _, _, _, _, _, dq, dv = case["shape"]
    inputs, reference = make_reference(case, seed)
    hf_tile, dao_tile = policy_tiles(dq, dv, inputs[-1])
    known_tiles = {f"tile_{m}x{n}": (m, n) for m, n in TILES}
    known_tiles.update(hf_stock=hf_tile, aa_tile_64x64=(64, 64))
    if "methods" in case:
        candidates = {name: raw[name] for name in case["methods"]}
    else:
        candidates = dict(raw)
        if not case.get("aa"):
            del candidates["aa_tile_64x64"]
    results, calls, outputs = {}, {}, {}
    if mode != "eager":
        torch._dynamo.reset()

    # Calibrate the same graph depth for the case's eager candidates.
    graph_depth = None
    for name, run in candidates.items():
        tile = known_tiles.get(name)
        smem = shared_bytes(dq, dv, tile) if tile else None
        if smem is not None and smem > SHARED_LIMIT:
            results[name] = {"status": "predicted_capacity", "tile": tile, "estimated_shared_bytes": smem}
            continue
        stage = "native_reference"
        try:
            native_out, lse = run(*inputs, True)
            torch.cuda.synchronize()
            if lse is None:
                raise ValueError("Native return_lse=True did not return LSE")
            relative, lse_error = reference_errors(native_out, lse, reference, case["dtype"])

            def invoke(fn=timed[name]):
                if mode != "eager":
                    torch.compiler.cudagraph_mark_step_begin()
                return fn(*inputs)

            stage = "warmup"
            for _ in range(3):
                invoke()
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            observed = invoke()
            torch.cuda.synchronize()
            peak_delta = torch.cuda.max_memory_allocated() - before
            stage = "mode_reference"
            mode_relative, _ = reference_errors(observed, None, reference, case["dtype"])
            del observed, native_out, lse
            stage = "timing_setup"
            depth = 1
            replay_relative = None
            if mode == "eager":
                if graph_depth is None:
                    graph_depth = min(32, max(1, math.ceil(150 / max(event_us(invoke, 3), 1))))
                depth = graph_depth
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(depth):
                        graph_output = invoke()
                graph.replay()
                torch.cuda.synchronize()
                stage = "graph_reference"
                replay_relative, _ = reference_errors(graph_output, None, reference, case["dtype"])
                outputs[name] = graph_output
                invoke = graph.replay
            stage = "timing_setup"
            repeats = None if correctness_only else min(2048, max(1, math.ceil(30000 / max(event_us(invoke, 3), 0.1))))
            if not correctness_only:
                calls[name] = invoke, repeats, depth
            results[name] = {"status": "ok", "tile": tile, "estimated_shared_bytes": smem,
                             "output_relative_l2": replay_relative if replay_relative is not None else mode_relative,
                             "native_output_relative_l2": relative, "mode_output_relative_l2": mode_relative,
                             "replay_output_relative_l2": replay_relative, "native_lse_max_abs": lse_error,
                             "peak_allocated_delta_bytes": peak_delta, "graph_depth": depth,
                             "replays_per_window": repeats, "us": []}
        except Exception as exc:
            if poisoned_cuda(exc):
                raise
            results[name] = failure(exc, stage)
    order = list(calls)
    random.Random(f"{seed}:{case['id']}").shuffle(order)
    window_orders = [order if (i + seed // 10) % 2 == 0 else order[::-1] for i in range(windows)]
    for window_order in window_orders:
        for name in window_order:
            invoke, repeats, depth = calls[name]
            results[name]["us"].append(event_us(invoke, repeats) / depth)
    return {**case, "timing": "explicit_cuda_graph" if mode == "eager" else "compiled_caller",
            "hf_default_tile": hf_tile, "dao_initial_same_body_tile": dao_tile,
            "strides": [tensor.stride() for tensor in inputs[:3]], "window_orders": window_orders, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--split", choices=("discovery", "holdout"), default="discovery")
    parser.add_argument("--case-id", help="Run one case for an integration check.")
    parser.add_argument("--allow-unsafe-asymmetric", action="store_true",
                        help="Permit one Dv > D case in this process")
    parser.add_argument("--correctness-only", action="store_true",
                        help="Check outputs against the reference without timing")
    args = parser.parse_args()
    if args.allow_unsafe_asymmetric and not args.case_id:
        parser.error("--allow-unsafe-asymmetric requires --case-id for process isolation")
    manifest = json.loads(args.manifest.read_text())
    if args.seed not in manifest["seeds"] or manifest["windows"] != 5:
        parser.error("The manifest must register this seed and five windows")
    selected = [case for case in manifest["cases"] if case["split"] == args.split
                and (args.case_id is None or case["id"] == args.case_id)]
    skipped = [{"id": case["id"], "shape": case["shape"], "reason": "Dv > D requires isolated opt-in"}
               for case in selected if not args.allow_unsafe_asymmetric and case["shape"][6] > case["shape"][5]]
    cases = [case for case in selected if args.allow_unsafe_asymmetric or case["shape"][6] <= case["shape"][5]]
    if skipped:
        print(f"Skipped {len(skipped)} Dv > D cases; use --allow-unsafe-asymmetric with --case-id", flush=True)
    if not cases:
        parser.error("The case selection is empty")
    random.Random(args.seed).shuffle(cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.init()
    if torch.cuda.get_device_capability() != (12, 1):
        raise RuntimeError("This benchmark uses GB10 (SM121) resource limits.")
    raw, timed, provenance = setup_methods(args.mode)
    identity = {"loader_sha256": digest(Path(__file__).with_name("hf_bundle.py")),
                "seed": args.seed, "mode": args.mode, "split": args.split, "case_id": args.case_id,
                "allow_unsafe_asymmetric": args.allow_unsafe_asymmetric, "correctness_only": args.correctness_only,
                "manifest_sha256": digest(args.manifest), "script_sha256": digest(Path(__file__)),
                "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                "sources": provenance, "window_count": manifest["windows"], "case_count": len(cases),
                "skipped_cases": skipped}
    doc = {**identity, "complete": False, "cases": []}
    if args.output.exists():
        doc = json.loads(args.output.read_text())
        if any(doc.get(key) != value for key, value in identity.items()):
            raise RuntimeError(f"Result identity changed: {args.output}")
    done = {case["id"] for case in doc["cases"]}
    previous = doc.pop("active_case", None)
    if previous is not None:
        # A native process can exit on a poisoned CUDA context. Preserve the failing case on resume.
        doc["cases"].append({**previous, "status": "interrupted", "results": {}})
        done.add(previous["id"])
        checkpoint(args.output, doc)
    for case in cases:
        if case["id"] in done:
            continue
        doc["active_case"] = case
        checkpoint(args.output, doc)
        try:
            with torch.inference_mode():
                result = measure(case, args.mode, args.seed, manifest["windows"], raw, timed, args.correctness_only)
        except Exception as exc:
            result = {**case, **failure(exc, "case"), "results": {}}
            doc["cases"].append(result)
            doc.pop("active_case")
            checkpoint(args.output, doc)
            if poisoned_cuda(exc):
                print(f"Restarting after CUDA error in {case['id']}: {exc}", flush=True)
                os.execv(sys.executable, [sys.executable, *sys.argv])
        else:
            doc["cases"].append(result)
            doc.pop("active_case")
            checkpoint(args.output, doc)
        good = sum(method.get("status") == "ok" for method in result["results"].values())
        print(f"{args.mode} seed={args.seed} {len(doc['cases'])}/{len(cases)} {case['id']} {case['shape']} ok={good}/{len(result['results'])}", flush=True)
    doc["complete"] = len(doc["cases"]) == len(cases)
    checkpoint(args.output, doc)


if __name__ == "__main__":
    main()
