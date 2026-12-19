"""Time the same W4 vocabulary with three address schedules on GB10."""

import argparse
from importlib import import_module
from pathlib import Path

import safetensors
import torch
from cuda.bindings import driver as cu

import accuracy
import dash_run
import evidence as ev
import indexed_head_check as check
import record as r
import retrieval_check
import search_check
import study


def unpack(pair):
    status, value = pair
    ev.check(status == cu.CUresult.CUDA_SUCCESS, "CUDA module failure")
    return value


def panel(project, w, bindings, dense, x):
    gold = torch.cat([torch.nn.functional.linear(row, dense) for row in x.split(1)])
    ev.check(
        gold.numel() == check.COUNT
        and gold.dtype == torch.bfloat16
        and torch.isfinite(gold).all().item(),
        "Incorrect reference",
    )
    result = {
        "input": accuracy.checksum(x),
        "reference": accuracy.checksum(gold),
        "eager": {},
        "graph": {},
        "runs": [],
    }
    graphs, outputs = {}, {}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())

    def apply(name):
        return project(bindings[name], x, w, interleaved=name != "split")

    with torch.cuda.stream(side):
        for name in check.MODES:
            actual = apply(name)
            result["eager"][name] = accuracy.checksum(actual)
            ev.check(result["reference"] == result["eager"][name], "Eager mismatch")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                out = apply(name)
            outputs[name] = out
            out.fill_(torch.nan)
            graph.replay()
            result["graph"][name] = accuracy.checksum(out)
            ev.check(result["reference"] == result["graph"][name], "Captured mismatch")
            graphs[name] = graph
        for _ in range(check.WARMUP):
            for g in graphs.values():
                g.replay()
        samples = []
        for perm in check.order():
            trial = []
            for name in perm:
                a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                graphs[name].replay()
                b.record()
                trial.append((name, a, b))
            samples.append(trial)
    side.synchronize()
    result["runs"] = [
        [[name, a.elapsed_time(b)] for name, a, b in trial] for trial in samples
    ]
    for out in outputs.values():
        ev.check(accuracy.checksum(out) == result["reference"], "Changed timed output")
    print(check.aggregate(result), flush=True)
    return result


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / "timing.json"
    ev.check(not dst.exists(), "Use a fresh folder")
    _, mtp = check.prior.control(a.inputs, True)
    ev.check(study.file_hash(a.cache) == mtp["source"], "Wrong W3 checkpoint")
    d = r.named_environment(
        {k: retrieval_check.source(k) for k in sorted(check.SOURCES)}
    )
    d.update(
        cache=mtp["source"],
        previous=check.OLD_HASH,
        keys=list(check.PANELS),
        panels={},
        warmup=check.WARMUP,
        elements=check.COUNT,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    ev.check(d["sources"][check.PTX] == check.NEW_HASH, "Use the indexed head build")
    api, *_ = dash_run.modules()
    packing = import_module(api.__name__ + ".packing")
    lanes = import_module(api.__name__ + ".lanes")
    pairs = import_module(api.__name__ + ".pairs")
    dev = torch.device("cuda", torch.cuda.current_device())
    w = packing.Packed((97, 2560, 2048), 4, 32, dev)
    with safetensors.safe_open(a.cache, framework="pt", device="cpu") as sf:
        for key, dst_tensor in w.named_buffers():
            src = sf.get_tensor("lm_head.packed." + key)
            ev.check(
                src.shape == dst_tensor.shape and src.dtype == dst_tensor.dtype,
                "Unexpected weight layout",
            )
            dst_tensor.copy_(src)
    dense = w.reference().view(ev.V, 2048)
    lanes.transform(w)
    binding = api.front.qualify(dev)
    old = unpack(cu.cuModuleLoadData(check.previous() + b"\0"))
    try:
        # Change only the function handle. Keep the same packing,
        # stream, shape, grid, output tensor layout and graph policy.
        fn = unpack(cu.cuModuleGetFunction(old, b"vocab4_d128"))
        pointer = (binding[0], binding[1] | {"vocab4_d128": fn}, binding[2])
        modes = {"split": binding, "pointer": pointer, "index": binding}
        gen = torch.Generator(device=dev).manual_seed(741)
        for kind in check.PANELS:
            x = torch.randn(
                (128, 2048), device=dev, dtype=torch.bfloat16, generator=gen
            )
            if kind == "edge":
                x[0].zero_()
                x[1].fill_(-0.0)
                for i, e in enumerate((-122, 51, -132, -113), 2):
                    x[i].mul_(2.0**e)
            d["panels"][kind] = panel(pairs._vocab4_groups, w, modes, dense, x)
        torch.cuda.synchronize()
    finally:
        ev.check(
            cu.cuModuleUnload(old)[0] == cu.CUresult.CUDA_SUCCESS,
            "Module cleanup failed",
        )
    d["verified"] = ev.fingerprint(d)
    check.report(d, a.inputs, True)
    r.save(dst, d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "inputs", "folder"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
