"""Compare ordered input projections on all Qwen4 attention weight matrices."""

import argparse
import importlib
from pathlib import Path

import kernels
import torch

import accuracy
import evidence as ev
import head_bench as bench
import input_panel_check as check
import record as r
import study
import summarize


def inspect(mod, binding, reader, i, rng):
    query = i % 4 == 3
    layer = f"model.language_model.layers.{i}."
    names = (
        ["self_attn.q_proj"]
        if query
        else ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]
    )
    channels = [8192] if query else [8192, 4096]
    raw = [
        reader.tensor(layer + name + ".weight", (n, 2048), torch.bfloat16).cuda()
        for name, n in zip(names, channels, strict=True)
    ]
    first = (mod.Projection if query else mod.QKV)(raw[0].view(-1, 2048, 2048), binding)
    second = None if query else mod.Projection(raw[1].view(-1, 2048, 2048), binding)
    x = torch.randn(
        check.ROWS, 1, 2048, generator=rng, dtype=torch.bfloat16, device="cuda"
    )
    pieces = x.split(32)

    def two(part):
        rows = []
        for sub in part.split(16):
            t = torch.cat(sub.split(8))
            rows.append((first.linear(t),) if query else mod.joint(t, first, second))
        return rows

    def one(part):
        return [mod.panel(torch.cat(part.split(8)), first, second)]

    def full(op):
        return [
            torch.cat(t)
            for t in zip(
                *(result for part in pieces for result in op(part)), strict=True
            )
        ]

    ref = [
        torch.cat([torch.nn.functional.linear(t, w) for t in x.split(1)]) for w in raw
    ]
    digests = {}
    for name, values in (("single", ref), ("two", full(two)), ("one", full(one))):
        for gold, y in zip(ref, values, strict=True):
            ev.check(
                y.shape == gold.shape
                and y.dtype == gold.dtype == torch.bfloat16
                and torch.equal(y.view(torch.int16), gold.view(torch.int16)),
                f"Changed attention bits at layer {i}, {name}",
            )
        digests[name] = [accuracy.checksum(t) for t in values]
    row = {
        "layer": i,
        "kind": "query" if query else "joint",
        "rows": len(x),
        "channels": channels,
        "inputs": accuracy.checksum(x),
        "weights": [accuracy.checksum(t) for t in raw],
        "digests": digests,
        "us": bench.run_events({"two": two, "one": one}, pieces),
    }
    summary = check.verify_layer(row, i)
    print(i, row["kind"], summary["median_ratio"], flush=True)
    return row


@torch.inference_mode()
def run(a):
    r.setup()
    dest = a.out / "inputs.json"
    ev.check(not dest.exists(), "Choose a fresh input panel record")
    data = r.environment(
        [summarize.SOURCES.get(name, ev.HERE) / name for name in sorted(check.SOURCES)]
    )
    data.update(
        input_seed=check.SEED, build=study.experiment.check_build(ev.HERE), layers=[]
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    mod = importlib.import_module(api.__name__ + ".qkv")
    device = torch.device("cuda:0")
    rng = torch.Generator(device=device).manual_seed(check.SEED)
    binding = mod.qualify(device, projections=True)
    reader = api.loader._Shards(a.root)
    for i in range(40):
        data["layers"].append(inspect(mod, binding, reader, i, rng))
    data["verified"] = ev.fingerprint(data)
    check.validate(data, ev.read(a.records / "reference.json"), git=True)
    r.save(dest, data)
    print("verified", data["verified"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("records", type=Path)
    cli.add_argument("out", type=Path)
    run(cli.parse_args())
