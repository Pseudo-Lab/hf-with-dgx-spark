"""Calibrate neither prompts nor activations. Refit the archived H16 sample."""

import argparse
from pathlib import Path

import kernels
import torch
from safetensors import safe_open

import cyclic_check as cyclic
import evidence as ev
import h16_polish_check as check
import h16_shards_run as shards
import record
import retrieval_check
import study
from cyclic_weights import digest


def state(z):
    return {k: digest(v) for k, v in z.named_buffers()}


def measure(api, x, p, z, method):
    if method == "stored":
        model, sec = z, 0.0
    else:
        start = record.clock()
        model = api.polish_h16(x, p, z, search=method == "joint")
        sec = (record.clock() - start) / 1e9
    y = model.reference()
    rust = model.restore()
    triton = api.kernels.unpack(model)
    for value in (rust, triton):
        ev.check(
            value.dtype == y.dtype
            and value.shape == y.shape
            and torch.equal(value.view(torch.int16), y.view(torch.int16)),
            "Wrong decoder output",
        )
    d = x.double() - y.double()
    err = (d * p[:, None].double()).square().view(-1, 128).sum(1)
    plain = d.square().view(-1, 128).sum(1)
    entry = {
        "buffers": state(model),
        "decoded": digest(y),
        "rust": digest(rust),
        "triton": digest(triton),
        "weighted_sse": float(err.sum()),
        "sse": float(plain.sum()),
        "seconds": sec,
        "bytes": model.nbytes,
    }
    return entry, (err, plain, y, model)


def delta(a, b):
    ew, es, y, left = a
    vw, vs, z, right = b
    diff = (y.view(torch.int16) != z.view(torch.int16)).view(-1, 128)
    changed = diff.any(1)
    ev.check(
        bool((ew >= vw).all())
        and bool((es >= vs).all())
        and torch.equal(ew > vw, changed),
        "Worse panel",
    )
    si = left.scale.view(torch.int16)
    sj = right.scale.view(torch.int16)
    ci, cj = left.code, right.code
    shared = ci[..., 2] ^ cj[..., 2]
    ev.check(not bool(((shared >> 24) & 15).any()), "Changed basis")
    ev.check(not bool(((si ^ sj) < 0).any()), "Changed scale sign")
    return {
        "panels": len(ew),
        "improved": int(changed.sum()),
        "changed": int(diff.sum()),
        "plain_improved": int((es > vs).sum()),
        "scale": int((si != sj).sum()),
        "gain": int((shared >> 28 != 0).sum()),
        "signs": int(
            (
                ((ci[..., :2] != cj[..., :2]).any(-1)) | ((shared & 0x00FFFFFF) != 0)
            ).sum()
        ),
    }


def sample(api, x, p, z, part):
    rows = {}
    traces = {}
    for key in check.ORDER:
        rows[key], traces[key] = measure(api, x, p, z, key)
    ev.check(state(z) == rows["stored"]["buffers"], "Modified original")
    return {
        "part": part,
        "input_sha256": digest(x),
        "prior": digest(p),
        "methods": rows,
        "pairs": {a + "-" + b: delta(traces[a], traces[b]) for a, b in check.PAIRS},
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
    file = a.private / "parity-h16.safetensors"
    sha = study.file_hash(file)
    ev.check(sha == real["cache"], "Different H16 cache")
    data.update(
        cache=sha,
        shards=real["verified"],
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
                    api.polish_h16(x, p, z)
                    record.clock()
                row = sample(api, x, p, z, key)
                row.update(layer=i, expert=j)
                data["rows"].append(row)
                print(
                    i,
                    key,
                    round(row["methods"]["joint"]["seconds"], 4),
                    row["pairs"]["stored-joint"]["improved"],
                    flush=True,
                )
    data["verified"] = ev.fingerprint(data)
    check.audit(data, real, git=True)
    record.save(dest, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--shards", type=Path, default=check.SHARDS)
    run(p.parse_args())
