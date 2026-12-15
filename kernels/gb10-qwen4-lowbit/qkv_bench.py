"""QKV tiles over the same weights and inputs as the public projection panel."""

import argparse
import hashlib
import importlib
import subprocess
from pathlib import Path

import kernels
import torch

import accuracy
import evidence as ev
import lane_bench as lane
import lane_check as grid
import qkv_check as check
import record as r
import retrieval_check
import study


def original(api):
    """The released D/2 path in a second module, with identical exponent tiles."""
    from cuda.bindings import driver as cu

    ptx = subprocess.check_output(
        ["git", "show", f"{check.PAIR_REV}:{check.PAIR_PATH}"], cwd=ev.ROOT
    )
    ev.check(hashlib.sha256(ptx).hexdigest() == check.PAIR_PTX, "Wrong baseline PTX")

    def unwrap(result):
        status, value = result
        ev.check(status == cu.CUresult.CUDA_SUCCESS, "Cannot load baseline PTX")
        return value

    module = unwrap(cu.cuModuleLoadData(ptx + b"\0"))
    handles = {
        d: unwrap(cu.cuModuleGetFunction(module, f"qkv_d{d}".encode("ascii")))
        for d, _ in check.WARPS
    }

    def project(x, w):
        n = x.size(0)
        width, warps = next((d, t) for d, t in check.WARPS if n <= d)
        words = x if n == 1 else api.pairs._pack_words(x, n, 2048, width, 2)
        out = x.new_empty((width, 8192))
        tile = w.tiles
        api.front._launch(
            handles[width],
            4096 // warps,
            32 * warps,
            words,
            tile.low,
            tile.high,
            tile.literals,
            out,
        )
        return out[:n].view(n, 1, 8192)

    return module, project


def measure(api, binding, raw, layouts, d, original_project):
    rng = torch.Generator(device="cuda").manual_seed(741 + d)
    xs = [
        torch.randn(d, 1, 2048, dtype=torch.bfloat16, device="cuda", generator=rng)
        for _ in raw
    ]
    gold = [
        torch.cat([torch.nn.functional.linear(row, w) for row in x.split(1)])
        for x, w in zip(xs, raw, strict=True)
    ]

    def project(x, w):
        return api.pairs.project(binding, x, w)

    graphs = {
        key: lane.execute(
            original_project if key == "pairs" else project,
            list(zip(xs, matrices, strict=True)),
        )
        for key, matrices in layouts.items()
    }
    target = lane.digest(gold)
    times = {key: [] for key in graphs}
    for _, result in graphs.values():
        ev.check(lane.digest(result) == target, "QKV differed before measurement")
    for i in range(grid.ROUNDS):
        for key in check.ORDERS[i % len(check.ORDERS)]:
            times[key].append(lane.elapsed(graphs[key][0]))
    return {
        "width": d,
        "input": lane.digest(xs),
        "control": target,
        "runs": {
            key: {"ms": times[key], "output": lane.digest(result)}
            for key, (_, result) in graphs.items()
        },
    }


@torch.inference_mode()
def run(args):
    path = args.folder / "qkv.json"
    ev.check(not path.exists(), "Choose an empty experiment folder")
    r.setup()
    data = r.environment([retrieval_check.source(f) for f in sorted(check.SOURCES)])
    data["build"] = {ev.HERE.name: study.experiment.check_build(ev.HERE)}
    api = kernels.get_local_kernel(ev.HERE / "build")
    mod = importlib.import_module(api.__name__ + ".qkv")
    binding = mod.qualify(torch.device("cuda:0"))
    reader = api.loader._Shards(args.root)
    raw = []
    module, original_project = original(api)
    layouts = {key: [] for key in check.TRIO}
    for index in grid.LAYERS:
        key = f"model.language_model.layers.{index}.linear_attn.in_proj_qkv.weight"
        w = reader.tensor(key, (8192, 2048), torch.bfloat16).cuda()
        raw.append(w)
        prior = api.lossless.encode(w.view(mod.QKV.shape))
        api.lanes.transform(prior)
        layouts["prior"].append(prior)
        layouts["rust"].append(mod.QKV(w.view(mod.QKV.shape), binding))
    layouts["pairs"] = layouts["rust"]
    data.update(
        pair_ptx=check.PAIR_PTX,
        order=[list(x) for x in check.ORDERS],
        vector_widths=list(mod.VECTOR),
        layers=list(grid.LAYERS),
        repeats=grid.REPEATS,
        rounds=grid.ROUNDS,
        source=[accuracy.checksum(w) for w in raw],
        restored={
            tag: lane.digest(
                [api.kernels.unpack(w).reshape(8192, 2048) for w in weights]
            )
            for tag, weights in layouts.items()
        },
        storage={
            tag: sum(w.nbytes for w in weights) for tag, weights in layouts.items()
        },
        warps=[list(p) for p in sorted(mod.WARPS.items())],
        cases=[
            measure(api, binding, raw, layouts, d, original_project)
            for d in grid.WIDTHS
        ],
    )
    from cuda.bindings import driver as cu

    ev.check(
        cu.cuModuleUnload(module)[0] == cu.CUresult.CUDA_SUCCESS,
        "Baseline module unload failed",
    )
    data["verified"] = ev.fingerprint(data)
    print(check.report(data, ev.read(args.records / "reference.json"), git=True))
    r.save(path, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    run(p.parse_args())
