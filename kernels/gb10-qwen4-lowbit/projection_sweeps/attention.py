"""CUDA Rust BF16 narrow attention search. Distinct early and late layers."""

import gc
import hashlib
import json
import os
import random
import struct
import sys
from importlib import import_module
from pathlib import Path
from statistics import median

import kernels
import torch
from cuda.bindings import driver as cu

if not __debug__:
    raise RuntimeError("Measurement requires assertion checks")

p = Path(os.environ["GB10_WORK"])
ck = Path(os.environ["CKPT"])
low = Path(os.environ["GB10_SOURCE"])
san = "memcheck" in sys.argv
torch.set_grad_enabled(False)
torch.set_num_threads(2)
device = torch.device("cuda", torch.cuda.current_device())
torch.empty(1, device=device)
torch.manual_seed(1180)
rng = random.Random(1180)


def checked(ret):
    assert ret[0] == cu.CUresult.CUDA_SUCCESS, ret
    return ret[1]


def attr(fn, key):
    return checked(
        cu.cuFuncGetAttribute(
            getattr(cu.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_" + key), fn
        )
    )


api = kernels.get_local_kernel(low / "build")
q = import_module(api.__name__ + ".qkv")
pack = import_module(api.__name__ + ".pairs")._pack_words
with torch.inference_mode():
    binding = q.qualify(device, projections=True)
trial = checked(
    cu.cuModuleLoadData(
        (p / "torch-ext/gb10_qwen4_lowbit/device.ptx").read_bytes() + b"\x00"
    )
)
plans = json.loads((p / "plans.json").read_text())
shards = json.loads((ck / "model.safetensors.index.json").read_bytes())["weight_map"]
dims = {"qkv": (2048, 12288), "query": (2048, 8192), "out": (4096, 2048)}
train = {"qkv": [0, 1, 2, 4], "query": [3, 7, 11, 15], "out": [0, 1, 3, 4]}
test = {"qkv": [34, 36, 37, 38], "query": [27, 31, 35, 39], "out": [34, 35, 36, 38]}
sha = {}


def get(layer, side, m, k):
    sparse = layer % 4 == 3
    op = "self_attn" if sparse else "linear_attn"
    name = f"model.language_model.layers.{layer}.{op}.{side}.weight"
    path = ck / shards[name]
    assert path.parent == ck and path.suffix == ".safetensors"
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        assert 0 < n <= 16777216
        row = json.loads(f.read(n))[name]
        a, b = row["data_offsets"]
        assert row["dtype"] == "BF16" and row["shape"] == [m, k] and b - a == m * k * 2
        f.seek(8 + n + a)
        raw = bytearray(b - a)
        assert f.readinto(raw) == len(raw)
        sha[name] = hashlib.sha256(raw).hexdigest()
    return torch.frombuffer(raw, dtype=torch.bfloat16).view(m, k).to(device)


def matrices(layer, mode, k):
    if mode == "qkv":
        return [get(layer, "in_proj_qkv", 8192, k), get(layer, "in_proj_z", 4096, k)]
    if mode == "query":
        return [get(layer, "q_proj", 8192, k)]
    return [get(layer, "o_proj" if layer % 4 == 3 else "out_proj", 2048, k)]


def info(raw, mode):
    args = []
    alive = []
    for i, w in enumerate(raw):
        cls = q.QKV if mode == "qkv" and i == 0 else q.Projection
        op = cls(w.view(-1, 2048, w.shape[1]), binding)
        alive.append(op)
        args.extend((op.tiles.low, op.tiles.high, op.tiles.literals))
    return alive, args


def jobs(mode, k, d, select=None):
    if k == 4096:
        if d == 1:
            name = "attn_out_shared"
            warps = q.SHARED_WARPS
        else:
            name = f"attn_out_d{d}"
            warps = q.OUTPUT_WARPS[d]
    else:
        name = f"attn_in_d{d}"
        warps = q.INPUT_WARPS[d]
    entries = {"base": (binding[1][name], warps)}
    for i, z in enumerate(plans):
        if z[:2] != [k, d]:
            continue
        func = checked(cu.cuModuleGetFunction(trial, f"narrow_bf_{i}".encode()))
        for w in [2] if san else [1, 2, 4, 8]:
            tag = f"{i}-{w}"
            if select is not None and tag != select:
                continue
            if attr(func, "MAX_THREADS_PER_BLOCK") >= 32 * w:
                entries[tag] = (func, w)
    return entries


def inputs(mode, group, d, n):
    args = []
    k, m = dims[mode]
    for raw, tensors in group:
        x = torch.randn(n, k, device=device, dtype=torch.bfloat16)
        if n >= 2 and san:
            x[0].zero_()
        y = x.new_full((d * m,), float("nan"))
        pack_x = x if n == 1 else pack(x, n, k, d, 8 if d >= 6 else 2)
        xs = torch.nn.functional.pad(x, (0, 0, 0, d - n))
        gold = torch.cat(
            [
                torch.cat(
                    [torch.nn.functional.linear(v, w) for v in xs.split(1)]
                ).flatten()
                for w in raw
            ]
        )
        assert gold.shape == y.shape and torch.isfinite(gold).all()
        args.append((pack_x, tensors, y, gold))
    return args


def launch(mode, job, args, baseline):
    fn, warps = job
    k, m = dims[mode]
    for x, raw, y, _ in args:
        params = raw if mode == "qkv" or (baseline and k == 4096) else raw + raw
        binding[2](fn, m // (2 * warps), 32 * warps, x, *params, y)


def compare(args, label):
    for i, (_, _, y, ref) in enumerate(args):
        a, b = y.view(torch.int16), ref.view(torch.int16)
        if not torch.equal(a, b):
            raise ValueError((label, i, int((a != b).sum().item()), len(a)))


def reset(args):
    for _, _, y, _ in args:
        y.fill_(float("nan"))


def measure(group, mode, d, phase, selected=None):
    k, _m = dims[mode]
    options = jobs(mode, k, d, selected)
    lengths = [d] if phase == "fit" or d <= 2 else [d - 1, d]
    tensors = [inputs(mode, group, d, n) for n in lengths]
    args = tensors[-1]
    records = {}
    graphs = {}
    for key, (fn, w) in options.items():
        for n, a in zip(lengths, tensors):
            reset(a)
            launch(mode, (fn, w), a, key == "base")
            compare(a, (mode, phase, n, key))
        if san:
            continue
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        launch(mode, (fn, w), args, key == "base")
        graph.capture_end()
        reset(args)
        graph.replay()
        compare(args, (mode, phase, d, key, "graph"))
        graphs[key] = graph
        records[key] = {
            "regs": attr(fn, "NUM_REGS"),
            "local": attr(fn, "LOCAL_SIZE_BYTES"),
            "us": [],
        }
    if san:
        print(mode, d, len(options), "matched", flush=True)
        return
    names = list(options)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(len(options) + 1)]
    for r in range(11 if phase == "fit" else 27):
        rng.shuffle(names)
        ev[0].record()
        for i, key in enumerate(names, 1):
            graphs[key].replay()
            ev[i].record()
        ev[-1].synchronize()
        if r >= 2:
            for i, key in enumerate(names):
                records[key]["us"].append(
                    ev[i].elapsed_time(ev[i + 1]) * 1000 / len(group)
                )
    return records


def judge(phase, sets, chosen, out):
    for mode, layers in sets.items():
        group = []
        keep = []
        k, _m = dims[mode]
        for layer in layers[:1] if san else layers:
            raw = matrices(layer, mode, k)
            if san:
                for w in raw:
                    w[0, :] = 0
                    w[1, :] = -0.0
                    w[2, :] = 0.03125
                    w[3, ::8] *= 2**22
                    w[4].fill_(torch.finfo(w.dtype).tiny)
            mats, args = info(raw, mode)
            group.append((raw, args))
            keep.extend(mats)
        for d in (1, 2, 4, 6, 8):
            tag = f"{mode}-{d}"
            records = measure(group, mode, d, phase, chosen.get(tag))
            if not san:
                out[phase][tag] = records
                scores = {k: median(v["us"]) for k, v in records.items()}
                if phase == "fit":
                    eligible = {
                        k: v
                        for k, v in scores.items()
                        if k != "base" and not records[k]["local"]
                    }
                    chosen[tag] = min(eligible, key=eligible.get)
                opt = chosen[tag]
                print(
                    phase,
                    tag,
                    opt,
                    round(scores["base"], 3),
                    round(scores[opt], 3),
                    round(scores["base"] / scores[opt], 4),
                    flush=True,
                )
                (p / "timing.json").write_text(json.dumps(out, allow_nan=False))
        torch.cuda.synchronize()
        del group, keep
        gc.collect()


stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.inference_mode(), torch.cuda.stream(stream):
    chosen = {}
    out = {
        "train": train,
        "test": test,
        "weights": sha,
        "choices": chosen,
        "fit": {},
        "holdout": {},
    }
    if san:
        judge("san", train, chosen, out)
    else:
        judge("fit", train, chosen, out)
        judge("holdout", test, chosen, out)
stream.synchronize()
print("done")
