"""QKV tiles over the same weights and inputs as the public projection panel."""

import argparse
import importlib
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


def measure(api, binding, raw, layouts, d):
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
        key: lane.execute(project, list(zip(xs, matrices, strict=True)))
        for key, matrices in layouts.items()
    }
    target = lane.digest(gold)
    times = {key: [] for key in graphs}
    for _, result in graphs.values():
        ev.check(lane.digest(result) == target, "QKV differed before measurement")
    for i in range(grid.ROUNDS):
        for key in check.PATHS if i % 2 == 0 else reversed(check.PATHS):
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
    layouts = {key: [] for key in check.PATHS}
    for index in grid.LAYERS:
        key = f"model.language_model.layers.{index}.linear_attn.in_proj_qkv.weight"
        w = reader.tensor(key, (8192, 2048), torch.bfloat16).cuda()
        raw.append(w)
        prior = api.lossless.encode(w.view(mod.QKV.shape))
        api.lanes.transform(prior)
        layouts["prior"].append(prior)
        layouts["rust"].append(mod.QKV(w.view(mod.QKV.shape), binding))
    data.update(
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
        cases=[measure(api, binding, raw, layouts, d) for d in grid.WIDTHS],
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
