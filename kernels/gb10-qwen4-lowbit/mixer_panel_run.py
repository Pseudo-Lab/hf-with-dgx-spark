"""Compare all 81 raw activation and residual mixer pairs."""

import argparse
import importlib
from pathlib import Path
from types import SimpleNamespace

import kernels
import torch

import accuracy
import evidence as ev
import head_bench as bench
import mixer_panel_check as check
import record as r
import study
import summarize


def partials(hyper, x, w):
    n, _, k = x.shape
    _, m, k = w.shape
    y = x.new_empty((n, 43 if k == 8192 else 1, m))
    hyper._hcproj[(m // 16, 43 if k == 8192 else 1)](
        x.view(torch.int32),
        w.low.view(torch.int32),
        None if w.bits == 8 else w.high,
        w.scale if w.bits == 8 else w.tags,
        None if w.bits == 8 else w.literals.view(torch.int32),
        None,
        y,
        m,
        k,
        w.bits,
        1,
        n,
        num_warps=1,
        num_stages=1,
    )
    return y


def inspect(mod, binding, reader, i, rng, frag, table, *, int8=False):
    name = check.path(i)
    raw, weights, original = [], [], []
    for suffix, shape in zip(("down", "up"), (mod._DOWN, mod._UP), strict=True):
        t = reader.tensor(
            name + ".input_mix_weight_" + suffix + ".weight", shape[1:], torch.bfloat16
        ).cuda()
        if int8:
            original.append(accuracy.checksum(t))
            w = mod.symmetric.pack(t.view(shape))
            raw.append(w.reference()[0])
            mod.symmetric.transform(w, fragments=True)
            ev.check(
                accuracy.checksum(raw[-1]) == accuracy.checksum(w.reference()),
                "Reordered mixer differs",
            )
        else:
            raw.append(t)
            w = mod.lossless.encode(t.view(shape))
            frag.transform(w)
        ev.check(
            mod._layout(w, shape, t.device) and mod._tags(w).item(), "Bad mixer layout"
        )
        weights.append(w)
    down, up = weights
    op = SimpleNamespace(
        input_mix_weight_down=SimpleNamespace(packed=down),
        input_mix_weight_up=SimpleNamespace(packed=up),
    )
    x = torch.randn(
        check.ROWS, 1, 8192, generator=rng, device="cuda", dtype=torch.bfloat16
    )

    def individual(batch, matrix):
        return torch.cat(
            [torch.nn.functional.linear(t, matrix) for t in batch.split(1)]
        )

    def stripe(batch):
        return [
            mod.hyper.block(mod.hyper.block(t, down, act=table), up)
            for t in batch.split(16)
        ]

    def combined(batch):
        return mod.project(binding, batch, op, table)

    def compare(outputs):
        ref = next(iter(outputs.values()))
        for t in outputs.values():
            ev.check(
                t.shape == ref.shape
                and t.dtype == ref.dtype == torch.bfloat16
                and torch.equal(t.view(torch.int16), ref.view(torch.int16)),
                f"Different mixer bits at {name}",
            )
        return {k: accuracy.checksum(t) for k, t in outputs.items()}

    old = torch.cat([partials(mod.hyper, t, down) for t in x.split(16)])
    fused = mod._project(binding, x, down)
    chunks = compare({"stripes": old, "rust": fused})
    reduced = x.new_empty((check.ROWS, 1, 256))
    for j in range(check.ROWS):
        mod.hyper._finish[(8,)](fused[j], reduced[j], num_warps=1)
    pre = individual(x, raw[0])
    reduced_hash = compare({"single": pre, "rust": reduced})
    inner = torch.nn.functional.silu(pre * 0.25)
    activations = torch.empty_like(inner)
    mod.hyper._activation[(8 * check.ROWS,)](
        fused, activations, table, num_warps=1, enable_fp_fusion=False
    )
    activated = compare({"single": inner, "rust": activations})
    results = compare(
        {
            "single": individual(inner, raw[1]),
            "stripes": torch.cat(stripe(x)),
            "rust": combined(x),
        }
    )
    row = {
        "index": i,
        "path": name,
        "rows": len(x),
        "inputs": accuracy.checksum(x),
        "weights": [accuracy.checksum(t) for t in raw],
        "partials": chunks,
        "reduced": reduced_hash,
        "activated": activated,
        "results": results,
        "us": bench.run_events({"stripes": stripe, "rust": combined}, [x]),
    }
    if int8:
        row["original"] = original
    print(i, name, check.verify_layer(row, i)["median_ratio"], flush=True)
    return row


@torch.inference_mode()
def run(a):
    r.setup()
    dest = a.out / "mixers.json"
    ev.check(not dest.exists(), "Choose a fresh mixer panel record")
    data = r.environment(
        [summarize.SOURCES.get(name, ev.HERE) / name for name in sorted(check.SOURCES)]
    )
    data.update(
        input_seed=check.SEED, build=study.experiment.check_build(ev.HERE), layers=[]
    )
    if a.int8:
        data["format"] = "int8"
    api = kernels.get_local_kernel(ev.HERE / "build")
    mod = importlib.import_module(api.__name__ + ".mixer")
    device = torch.device("cuda:0")
    rng = torch.Generator(device=device).manual_seed(check.SEED)
    binding = mod.front.qualify(device)
    att = kernels.get_local_kernel(ev.HERE.parent / "gb10-qwen4-attention" / "build")
    table = att.tables.lookup(device)[0]
    frag = importlib.import_module(api.__name__ + ".loss_frag")
    reader = api.loader._Shards(a.root)
    for i in range(81):
        data["layers"].append(
            inspect(mod, binding, reader, i, rng, frag, table, int8=a.int8)
        )
    data["verified"] = ev.fingerprint(data)
    check.validate(
        data,
        ev.read(a.records / "reference.json"),
        git=True,
        original=check.original(a.int8),
    )
    r.save(dest, data)
    print("verified", data["verified"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("records", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--int8", action="store_true")
    run(cli.parse_args())
