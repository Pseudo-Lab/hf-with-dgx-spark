"""Evaluate role-aligned scales without calibration text on frozen expert weights."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import safetensors
import torch

import role_axis as codec
import role_axis_check as check
from role_axis_check import ev


def read(root, index, key, expert=None):
    with safetensors.safe_open(root / index[key], framework="pt", device="cpu") as sf:
        raw = (
            sf.get_tensor(key)
            if expert is None
            else sf.get_slice(key)[expert : expert + 1]
        )
        ev.check(raw.dtype == torch.bfloat16, "Expected original BF16 weights")
        return raw.contiguous().clone()


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()


def energy(a, prior):
    return [float(np.square(v).sum(dtype=np.float64)) for v in (a, a * prior)]


def probe(w, prior, part, signs):
    raw = w.squeeze(0).float().numpy()
    scales = prior.view(-1).numpy()
    result = {}
    for transform in ("native", "walsh"):
        change = transform == "walsh"
        x = codec.basis(raw, part, signs) if change else raw
        if change:
            y = codec.basis(x, part, signs, inverse=True)
            ev.check(np.allclose(raw, y, rtol=1e-5, atol=1e-6), "Unexpected inverse")
        for axis in ("out", "in"):
            vectors = np.ascontiguousarray(x if axis == "out" else x.T)
            first, base = codec.encode(vectors)
            for suffix in ("one", "sign", "trits"):
                payload = first
                restored = base
                if suffix != "one":
                    extra, delta = codec.encode(vectors - base, binary=suffix == "sign")
                    payload += extra
                    restored = base + delta
                matrix = restored if axis == "out" else restored.T
                if change:
                    matrix = codec.basis(matrix, part, signs, inverse=True)
                recon = torch.from_numpy(np.ascontiguousarray(matrix)).bfloat16()
                error = raw - recon.float().numpy()
                result[check.tag(transform, axis, suffix)] = {
                    "bytes": len(payload),
                    "packed": hashlib.sha256(payload).hexdigest(),
                    "decoded": digest(recon),
                    "sse": energy(error, scales),
                }
    return {"raw": digest(w), "energy": energy(raw, scales), "variants": result}


@torch.no_grad()
def run(root, folder):
    torch.set_num_threads(1)
    at = ev.HERE
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=at, text=True
    ).strip()
    spec = importlib.util.spec_from_file_location("moments", at / check.MOMENTS)
    moments = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(moments)
    signs = (
        np.random.default_rng(741).choice([-1, 1], size=(1, 2048)).astype(np.float32)
    )
    records = check.control()
    d = {
        "revision": ev.REVISION,
        "commit": commit,
        "source": {
            k: hashlib.sha256((at / k).read_bytes()).hexdigest() for k in check.SOURCES
        },
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "sign_mask": np.packbits(signs > 0, bitorder="little").tobytes().hex(),
        "control": records["verified"],
        "rows": [],
    }
    check.header(d, records, True)
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    for i in range(40):
        e = check.cyclic.index(i)
        start = "model.language_model.layers." + str(i) + "."
        gain = read(root, index, start + "mlp_hyper_connection.hc_norm.weight")
        prior = moments.incoming(gain)[e : e + 1]
        for part, m, k in check.cyclic.PARTS:
            w = read(root, index, start + "mlp.experts." + part + "_proj", e)
            ev.check(w.shape == (1, m, k), "Unexpected expert")
            row = {"layer": i, "expert": e, "part": part, "gain": digest(gain)} | probe(
                w, prior, part, signs
            )
            check.validate(row, records["rows"][len(d["rows"]) * 2], part, i)
            d["rows"].append(row)
            if part == "gate_up":
                prior = moments.hidden(w, prior)
        print("layer", i, flush=True)
    d["verified"] = ev.fingerprint(d)
    summary = check.report(d, records, True)
    folder.mkdir(exist_ok=True, parents=True)
    for name, data in (("sample", d), ("summary", summary)):
        with (folder / (name + ".json")).open("x") as output:
            json.dump(data, output, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    run(a.root, a.folder)
