"""Reopen W3 paths while retaining the exact H16 correction and payload width."""

import argparse
from pathlib import Path

import kernels
import torch
from safetensors import safe_open

import cyclic_check as cyclic
import evidence as ev
import h16_polish_run as previous
import h16_recode_check as check
import h16_shards_run as shards
import record
import retrieval_check
import study
from cyclic_weights import digest


def movement(api, left, right):
    t = previous.delta(left, right)
    a, b = left[-1].base, right[-1].base

    def unpack(x):
        return api.trellis._unpack(x.low, x.high.view(torch.uint8), 3)

    different = (unpack(a) != unpack(b)).reshape(-1, 16, 4, 2)
    paths = different.any(3).any(1)
    t.update(
        symbols=int(different.sum()),
        paths=int(paths.sum()),
        recoded=int(paths.any(1).sum()),
        low=int((a.low != b.low).view(-1, 16).any(1).sum()),
        high=int((a.high != b.high).view(-1, 8).any(1).sum()),
    )
    return t


def sample(api, x, p, z, part):
    rows = {}
    traces = {}
    original = previous.state(z)
    for name in check.METHODS:
        parent = (
            z
            if name == "joint"
            else traces["mixed" if name == "alternating" else "joint"][-1]
        )
        start = record.clock()
        if name in check.SEARCHES:
            model = api.recode_h16(
                x,
                p,
                parent,
                mode="mixed" if name == "blind" else name,
                residual=name != "blind",
            )
        else:
            model = api.polish_h16(x, p, parent)
        sec = (record.clock() - start) / 1e9
        rows[name], traces[name] = previous.measure(api, x, p, model, "stored")
        rows[name]["seconds"] = sec
    ev.check(previous.state(z) == original, "Modified the archived input")
    for name, trace in traces.items():
        ev.check(
            previous.state(trace[-1]) == rows[name]["buffers"],
            "Modified a previous candidate",
        )
    return {
        "part": part,
        "input_sha256": digest(x),
        "prior": digest(p),
        "methods": rows,
        "pairs": {
            a + "-" + b: movement(api, traces[a], traces[b]) for a, b in check.PAIRS
        },
    }


@torch.inference_mode()
def run(a):
    record.setup()
    dest = a.out / "weights.json"
    ev.check(not dest.exists(), "Choose a new output directory")
    data = record.environment(
        [retrieval_check.source(k) for k in sorted(check.SOURCES)]
    )
    real = ev.read(a.shards / "shards.json")
    control = ev.read(a.control / "weights.json")
    check.previous.audit(control, real, git=True)
    file = a.private / "parity-h16.safetensors"
    sha = study.file_hash(file)
    ev.check(sha == real["cache"], "Different H16 cache")
    data.update(
        cache=sha,
        control=control["verified"],
        rows=[],
        build={ev.HERE.name: study.experiment.check_build(ev.HERE)},
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    reader = api.loader._Shards(a.root)
    with safe_open(file, framework="pt", device="cpu") as h:
        for i in range(40):
            j = cyclic.index(i)
            prefix = api.loader.PREFIX + str(i) + "."
            gain = (
                reader.tensor(
                    prefix + "mlp_hyper_connection.hc_norm.weight",
                    (8192,),
                    torch.bfloat16,
                )
                .clone()
                .cuda()
            )
            for key, m, k in cyclic.PARTS:
                part = "up" if key == "gate_up" else "down"
                raw = reader.tensor(
                    prefix + "mlp.experts." + key + "_proj", (256, m, k), torch.bfloat16
                )
                x = raw[j : j + 1].clone().cuda()
                del raw
                if part == "up":
                    pi, pd = api.h16_priors(x, gain)
                p = pi if part == "up" else pd
                z = shards.cached(api, h, prefix + "mlp.experts." + part + ".", j, m, k)
                if not i:
                    warm = api.polish_h16(x, p, z)
                    api.recode_h16(x, p, warm)
                    record.clock()
                row = sample(api, x, p, z, key)
                row.update(layer=i, expert=j)
                check.item(row, control["rows"][len(data["rows"])])
                data["rows"].append(row)
                print(
                    i,
                    key,
                    round(row["methods"]["mixed"]["seconds"], 4),
                    row["pairs"]["joint-mixed"]["improved"],
                    flush=True,
                )
    data["verified"] = ev.fingerprint(data)
    check.audit(data, control, real, git=True)
    record.save(dest, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "out"):
        p.add_argument(k, type=Path)
    check.arguments(p)
    run(p.parse_args())
