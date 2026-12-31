"""Paired selector cost on GB10. This does not measure a generation."""

import argparse
import hashlib
import itertools
import json
from importlib import import_module
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from kernels import get_local_kernel

ROOT = Path(__file__).resolve().parent
WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512, 1024)
PATHS = ("float32", "bfloat16", "rust")


def captured(operation):
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=side):
        result = operation()
    torch.cuda.current_stream().wait_stream(side)
    return graph, result


def same(got, ref):
    if got.shape != ref.shape or got.dtype != ref.dtype or not torch.equal(got, ref):
        raise ArithmeticError("Argmax mismatch")


def at_width(kernel, width):
    api = import_module(kernel.__name__ + ".choice")
    stream = import_module(kernel.__name__ + ".stream").Stream
    x = torch.randn((width, 1, api.VOCAB), device="cuda", dtype=torch.bfloat16)
    saved = x.view(torch.int16).clone()
    torch.cuda.synchronize()
    start = perf_counter_ns()
    bank = api.Prepared([x])
    torch.cuda.synchronize()
    prep_ns = perf_counter_ns() - start
    a, b = stream.__new__(stream), stream.__new__(stream)
    a._rust_choice = None
    b._rust_choice = bank
    ops = {
        "float32": lambda: a._pick(x, False, None),
        "bfloat16": lambda: x[:, -1].argmax(-1, keepdim=True),
        "rust": lambda: b._pick(x, False, None),
    }
    expected = ops["float32"]()
    same(api.select(x), expected)
    for op in ops.values():
        for _ in range(3):
            same(op(), expected)
    entry = bank.entries[id(x)]
    graphs = {
        "float32": captured(ops["float32"]),
        "bfloat16": captured(ops["bfloat16"]),
        "rust": (entry.graph, entry.ids),
    }
    # Check both the newly captured graphs and the already bound Rust graph
    # change their IDs on *the same storage*. Stale replay cannot pass.
    replacement = (expected + 1) % api.VOCAB
    x[:, 0].scatter_(1, replacement, float("inf"))
    for graph, out in graphs.values():
        graph.replay()
        same(out, replacement)
    x.view(torch.int16).copy_(saved)
    for graph, out in graphs.values():
        graph.replay()
        same(out, expected)
    first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    first.record()
    last.record()
    last.synchronize()
    repeat = max(3, min(256, 2048 // width))
    samples = []
    orders = list(itertools.permutations(PATHS))
    for j, order in enumerate(orders):
        for name in order:
            graph, out = graphs[name]
            op = ops[name]
            playback = graph.replay
            sample = {"block": j, "arm": name}
            for mode in ("wall", "graph") if j % 2 else ("graph", "wall"):
                torch.cuda.synchronize()
                if mode == "wall":
                    t0 = perf_counter_ns()
                    for _ in range(repeat):
                        y = op()
                    torch.cuda.synchronize()
                    sample["wall_ns"] = perf_counter_ns() - t0
                    same(y, expected)
                else:
                    first.record()
                    for _ in range(repeat):
                        playback()
                    last.record()
                    last.synchronize()
                    sample["graph_ms"] = first.elapsed_time(last)
                    same(out, expected)
            samples.append(sample)
    if bank.hits != 3 + len(orders) * repeat or not torch.equal(
        saved, x.view(torch.int16)
    ):
        raise RuntimeError("Guard fallback or modified logits")
    return {
        "rows": width,
        "repeat": repeat,
        "samples": samples,
        "prepare_ns": prep_ns,
        "fp32_copy_bytes": 4 * x.numel(),
        "tile_and_id_bytes": bank.nbytes,
        "lookups": bank.hits,
        "output_sha256": hashlib.sha256(expected.cpu().numpy().tobytes()).hexdigest(),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    kernel = get_local_kernel(ROOT / "build")
    meta = json.loads((ROOT / "build/torch-cuda/metadata.json").read_text())
    torch.manual_seed(8452)
    results = {
        "build": meta["id"],
        "source": meta["provenance"]["kernel"],
        "seed": 8452,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "trials": [],
    }
    for width in WIDTHS:
        record = at_width(kernel, width)
        results["trials"].append(record)
        totals = [
            round(
                median(
                    s[key] * factor / record["repeat"]
                    for s in record["samples"]
                    if s["arm"] == arm
                ),
                3,
            )
            for key, factor in [("graph_ms", 1000), ("wall_ns", 0.001)]
            for arm in PATHS
        ]
        print(width, "graph / wall us", totals, flush=True)
    with args.output.open("x") as file:
        json.dump(results, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
