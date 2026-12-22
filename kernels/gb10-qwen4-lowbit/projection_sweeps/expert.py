import gc
import itertools
import json
import os
import random
import statistics
import sys
from importlib import import_module, util
from pathlib import Path

import kernels
import torch
from cuda.bindings import driver as cu

import nested_run

if not __debug__:
    raise RuntimeError("Measurement requires assertion checks")

p = Path(os.environ["GB10_WORK"])
baseline = Path(os.environ["GB10_SOURCE"])
san = "memcheck" in sys.argv
ck = Path(os.environ["CKPT"])
torch.manual_seed(1776)
torch.set_num_threads(4)
device = torch.device("cuda", torch.cuda.current_device())
torch.empty(1, device=device)
rng = random.Random(1172)


def checked(result):
    assert result[0] == cu.CUresult.CUDA_SUCCESS, result
    return result[1]


def entry(mod, k):
    return checked(cu.cuModuleGetFunction(mod, k.encode("ascii")))


def attr(fn, key):
    return checked(
        cu.cuFuncGetAttribute(
            getattr(cu.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_" + key), fn
        )
    )


api = kernels.get_local_kernel(baseline / "build")
mod = import_module(api.__name__ + ".exponent")
spec = util.spec_from_file_location("trialbench", baseline / "benchmarks/benchmark.py")
bench = util.module_from_spec(spec)
spec.loader.exec_module(bench)
plan = bench.Qwen4ExpertJobs
with torch.inference_mode():
    funcs = mod.qualify(device)
trial = checked(
    cu.cuModuleLoadData(
        (p / "torch-ext/gb10_qwen4_lowbit" / "device.ptx").read_bytes() + b"\x00"
    )
)
plans = json.loads((p / "plans.json").read_text())
shards = json.loads((ck / "model.safetensors.index.json").read_text())["weight_map"]
panels = json.loads(
    (Path(os.environ["GB10_DATA"]) / "pair-model/model2.json").read_text()
)["matrices"]
data = {}


def load(layer, side, k, m):
    suffix = ("gate_up" if k == 2048 else "down") + "_proj"
    if san:
        w = torch.randn((16, m, k), device=device, dtype=torch.bfloat16) / 64
        w[0, 0, :] = 0
        w[1, 0, :] = 2**23
        w[2, 3, :] = -0.0
    else:
        cpu, wsha = nested_run.read(ck, shards, layer, suffix, m, k)
        assert wsha == panels[2 * layer + (k == 512)]["input"]
        w = cpu.to("cuda", copy=True)
        del cpu
    if san:
        special = torch.empty((1, m, k), device=device, dtype=torch.bfloat16)
        pat = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
        special.view(torch.int16).flatten().view(-1, 65536).copy_(pat)
        for v in (False, True):
            _ = create(special, v)
        special.fill_(0.03125)
        for v in (False, True):
            assert not create(special, v)[-1].numel()
    op = mod.Exponents(w, funcs)
    tables = [create(w, v) for v in [False, True]]
    args = {
        "shape": list(w.shape),
        "old": op.nbytes,
        "new": sum(t.nbytes for t in tables[0]),
        "literal_lanes": len(tables[0][-1]) // 16,
    }
    print(layer, side, args, flush=True)
    sizes[f"{layer}-{side}"] = args
    for n, profile in (
        [(1, "san"), (8, "san"), (94, "san")]
        if san
        else [
            (1, "single"),
            (8, "near"),
            (256, "spread"),
            (1024, "spread"),
            (1024, "common"),
            (1024, "random"),
        ]
    ):
        if san:
            rows = [([0] + [(i * 5 + j) % 15 + 1 for j in range(7)]) for i in range(n)]
        elif n <= 8:
            rows = [[(5 * i + j) % 256 for j in range(8)] for i in range(n)]
        elif profile == "random":
            rows = torch.rand(n, 256).topk(8).indices.tolist()
        else:
            rows = plan.labels(n, profile)
        measure(layer, side, n, profile, k, m, op, tables, w, rows)


def create(w, v):
    nums = w.numel()
    e, m, k = w.shape

    def buffer(size):
        return w.new_empty(size, dtype=torch.int32)

    g = nums // 2048
    low = buffer(nums // 4)
    high = buffer(nums // 8)
    mask = buffer(g)
    count = buffer(g)

    def call(name, *args):
        api.front._launch(
            entry(trial, "crest_" + name), e * m // 64, 128, *args, rows=k // 128
        )

    suffix = "4" if v else ""
    call("pack" + suffix, w, low, high, mask, count)
    end = count.cumsum(0, dtype=torch.int32)
    n = end[-1].item()
    assert 0 <= n <= nums // 64
    lit = buffer(16 * n)
    if n:
        call("side", w, mask, end, lit)
    table = (low, high, mask, end, lit)
    out = torch.empty_like(w)
    call("restore" + suffix, *table, out)
    assert torch.equal(w.view(torch.int16), out.view(torch.int16))
    return table


sizes = {}


def measure(layer, side, n, profile, k, m, op, tables, w, rows):
    ids = torch.tensor(rows, dtype=torch.long, device=device).flatten()
    x = torch.randn((n if k == 2048 else n * 8, k), device=device, dtype=torch.bfloat16)
    broad = n > 8
    if broad:
        items = {}
        for i, e in enumerate(itertools.chain.from_iterable(rows)):
            items.setdefault(e, []).append(i)
        keys = []
        for e, slots in sorted(items.items()):
            for offset in range(0, len(slots), 64):
                group = slots[offset : offset + 64]
                keys.append([e] + group + [-1] * (64 - len(group)))
        count = len(keys) + 1 if san else 252 + n // 8
        assert count >= len(keys)
        keys += [[-1] * 65] * (count - len(keys))
        meta = torch.tensor(keys, device=device, dtype=torch.int32)
    else:
        if n == 1:
            meta = ids
        else:
            meta = api.front._gather(funcs, ids.view(n, 8))
    u = x.repeat_interleave(8, 0) if k == 2048 else x
    ref = torch.cat(
        [
            torch.bmm(w.index_select(0, b), piece.unsqueeze(-1)).squeeze(-1)
            for b, piece in zip(ids.split(8), u.split(8), strict=True)
        ]
    )
    y = torch.empty_like(ref)

    def dispatch(fn, warps, buffers):
        api.front._launch(
            fn, m // (16 * warps), 32 * warps, x, *buffers, meta, y, rows=len(meta)
        )

    warps = (2 if k == 2048 else 4) if broad else (4 if k == 2048 else 8)
    name = ("broad_" if broad else "exp_") + side
    jobs = {"original": (funcs[1][name], warps, (op.low, op.high, op.literals))}
    for i, z in enumerate(plans):
        if z[-1] != broad:
            continue
        fn = entry(trial, f"crest_{k}_{i}")
        for warps in [4] if san else [2, 4, 8]:
            if attr(fn, "MAX_THREADS_PER_BLOCK") >= 32 * warps:
                jobs[f"{i}-{warps}"] = (fn, warps, tables[int(z[0])])
    graphs = {}
    stats = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name, args in jobs.items():
            y.fill_(float("nan"))
            dispatch(*args)
            if name == "original":
                print(
                    "reference",
                    n,
                    profile,
                    torch.count_nonzero(
                        y.view(torch.int16) != ref.view(torch.int16)
                    ).item(),
                    flush=True,
                )
                assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
            if not san:
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin()
                dispatch(*args)
                graph.capture_end()
                y.fill_(float("nan"))
                graph.replay()
                graphs[name] = graph
            assert torch.equal(y.view(torch.int16), ref.view(torch.int16)), (
                n,
                name,
                side,
                profile,
                torch.count_nonzero(
                    ref.view(torch.int16) != y.view(torch.int16)
                ).item(),
            )
            stats[name] = {
                "regs": attr(args[0], "NUM_REGS"),
                "local": attr(args[0], "LOCAL_SIZE_BYTES"),
                "ms": [],
            }
        if not san:
            names = list(jobs)
            ticks = [
                torch.cuda.Event(enable_timing=True) for _ in range(len(names) + 1)
            ]
            for r in range(11):
                rng.shuffle(names)
                ticks[0].record()
                for j, name in enumerate(names, 1):
                    for _ in range(32 if n == 1 else 6 if n == 8 else 1):
                        graphs[name].replay()
                    ticks[j].record()
                ticks[-1].synchronize()
                if r >= 2:
                    for j, name in enumerate(names):
                        stats[name]["ms"].append(
                            ticks[j].elapsed_time(ticks[j + 1])
                            / (32 if n == 1 else 6 if n == 8 else 1)
                        )
    stream.synchronize()
    if san:
        print("passed", side, len(jobs), flush=True)
        return
    tag = f"{layer}-{side}-{n}-{profile}"
    data[tag] = stats
    (p / "timing.json").write_text(json.dumps(data))
    med = {z: round(statistics.median(v["ms"]), 4) for z, v in stats.items()}
    print(
        tag,
        len(jobs),
        med["original"],
        sorted(med.items(), key=lambda v: v[1])[:5],
        flush=True,
    )


with torch.inference_mode():
    for l in [7] if san else [5, 31]:
        for side, k, m in [("up", 2048, 1024), ("down", 512, 2048)]:
            load(l, side, k, m)
            gc.collect()
            torch.cuda.empty_cache()
if not san:
    (p / "sizes.json").write_text(json.dumps(sizes))
print("done")
