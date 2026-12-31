"""Isolate single-token expert projections. No routing or token timing.

Weights and activations come from the local Qwen 4 files. Expert choices
are deliberately controlled. Visits and repeats are not model traces.
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from statistics import median

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from grouped import CUBIN, PTX, Device, bank, require


def raw(t):
    return t.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def digest(t):
    return hashlib.sha256(raw(t)).hexdigest()


def same(a, b):
    require(
        a.dtype == b.dtype == torch.bfloat16
        and a.shape == b.shape == (8, 2048)
        and torch.equal(a.view(torch.int16), b.view(torch.int16)),
        "Different expert output",
    )


def visit_plans():
    indices = list(range(256))
    random.Random(236198).shuffle(indices)
    return {
        "repeat": [indices[:8]] * 32,
        "rotate": [indices[i : i + 8] for i in range(0, 256, 8)],
    }


def schedules(names):
    rows = []
    order = sorted(names)
    rng = random.Random(62985)
    for _ in range(6):
        rng.shuffle(order)
        rows.append(order.copy())
        rows.append(order[::-1])
    return rows


def measure(dev, weights, x, keys):
    rec = {"ids": keys, "input": digest(x)}
    ids = torch.tensor(keys, dtype=torch.int64, device=x.device)
    order = dev.identity[:8]
    # Prearrange a dense bank in the precise route order. Even the
    # copy to this ideal layout is outside the time for the dense arm.
    distinct = len({expert for row in keys for expert in row})
    require(distinct in (8, 256), "Wrong number of distinct experts")
    idx = ids.flatten()[:distinct]
    dense = [
        dev.expand(w, key, idx) for w, key in zip(weights, ("up", "down"), strict=True)
    ]
    selected = [
        tuple(w[(8 * j) % distinct : (8 * j) % distinct + 8] for w in dense)
        for j in range(32)
    ]

    def predecoded(j):
        a, b = selected[j]
        values = dev.round("up", x[j : j + 1][order // 8])
        y = torch.bmm(values.unsqueeze(1), a.transpose(1, 2)).squeeze(1)
        return torch.bmm(dev.round("down", y).unsqueeze(1), b.transpose(1, 2)).squeeze(
            1
        )

    def expanded(j):
        return dev.single_token(x[j : j + 1], weights, ids[j : j + 1], reference=True)

    def tile(j):
        return dev.single_token(x[j : j + 1], weights, ids[j : j + 1])

    def single(j):
        return dev.vector(x[j : j + 1], weights, ids[j : j + 1], (2, 1))

    paths = {
        "predecoded": predecoded,
        "expanded": expanded,
        "tile": tile,
        "single": single,
    }
    ref = [predecoded(j) for j in range(32)]
    rec["output"] = digest(torch.stack(ref))
    graphs = {}
    outputs = {}
    for k, fn in paths.items():
        for j in range(32):
            same(fn(j), ref[j])
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=dev.stream):
            outputs[k] = [fn(j) for j in range(32)]
        graphs[k] = g
        for _ in range(3):
            g.replay()
        for a, b in zip(outputs[k], ref, strict=True):
            same(a, b)

    events = [torch.cuda.Event(enable_timing=True) for _ in range(len(paths) + 1)]
    for e in events:
        e.record()
    dev.stream.synchronize()
    seq = schedules(paths)
    clocks = {name: [] for name in paths}
    for run in seq:
        for j, name in enumerate(run):
            events[j].record()
            graphs[name].replay()
        events[-1].record()
        events[-1].synchronize()
        for j, name in enumerate(run):
            clocks[name].append(events[j].elapsed_time(events[j + 1]) * 1000 / 32)
        for values in outputs.values():
            for a, b in zip(values, ref, strict=True):
                same(a, b)
    rec.update(order=seq, timings_us=clocks)
    print({k: round(median(v), 4) for k, v in clocks.items()}, flush=True)
    return rec


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assembler", "cache", "input", "record", "result"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    require(__debug__ and not a.result.exists(), "Choose a new destination")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(62985)
    anchors = json.loads(a.record.read_text())["operands"]
    meta = json.loads((a.cache / "layer-00.json").read_bytes())
    doc = {
        "ptx": PTX,
        "cubin": CUBIN,
        "sha256": meta["sha256"],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "sources": {
            name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            for name in ("device.rs", "device.ptx", "grouped.py", "single.py")
        },
        "series": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        dev = Device(a.assembler)
        try:
            w = bank(a.cache, 0)
            require(
                sum(v.numel() for v in w) == 384 * 2**20, "Wrong expert layer bytes"
            )
            for key, n in (
                ("8192-1", 8192),
                ("pp1", 16676),
                ("32768-table", 32257),
                ("32768-1", 32768),
            ):
                src = load_file(a.input / f"{n}-0.safetensors")["up"]
                require(
                    src.shape == (1024, 2048)
                    and src.dtype == torch.bfloat16
                    and digest(src) == anchors[key][0]["hashes"]["up"]
                    and torch.isfinite(src).all().item(),
                    "Different source operands",
                )
                cases = {}
                for name, keys in visit_plans().items():
                    print(key, name, flush=True)
                    cases[name] = measure(dev, w, src[:32].cuda(), keys)
                doc["series"].append(
                    {"source": key, "sha256": digest(src), "cases": cases}
                )
            dev.stream.synchronize()
        finally:
            dev.close()
    doc["peak"] = torch.cuda.max_memory_allocated()
    with a.result.open("x") as f:
        f.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
