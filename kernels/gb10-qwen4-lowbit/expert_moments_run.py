"""Compare scale fits on the same 40 cyclic W3 expert samples. CPU only."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import safetensors
import torch

import expert_moments as fit
import expert_moments_check as check
from expert_moments_check import ev
from role_axis_run import digest, read


def record(terms, v, s, c, s0, c0):
    ref, own, dot = fit.energy(terms, v)
    return {
        "terms": [x.sum().item() for x in (ref, own, dot)],
        "abs_energy": (own - ref).abs().sum().item(),
        "down": digest(v),
        "scale": digest(s),
        "column": digest(c),
        "scale_changes": (s.view(torch.int16) != s0.view(torch.int16)).sum().item(),
        "column_changes": (c.view(torch.int16) != c0.view(torch.int16)).sum().item(),
    }


def sample(i, root, index, sf, moments):
    e = check.anchor.cyclic.index(i)
    start = f"model.language_model.layers.{i}."
    gain = read(root, index, start + "mlp_hyper_connection.hc_norm.weight")
    weights = moments.incoming(gain)[e]
    raw, decoded, buffers = [], [], []
    fixed = hashlib.sha256()
    for name, part in (("gate_up", "up"), ("down", "down")):
        raw.append(read(root, index, start + "mlp.experts." + name + "_proj", e)[0])
        key = start + "mlp.experts." + part + "."
        data = {
            k: (
                sf.get_tensor(key + k) if k == "bias" else sf.get_slice(key + k)[e]
            ).clone()
            for k in ("low", "high", "scale", "column", "bias")
        }
        buffers.append({k: digest(v) for k, v in data.items()})
        for k, v in data.items():
            if part == "up" or k not in ("scale", "column"):
                fixed.update(v.contiguous().view(torch.uint8).numpy())
        code = fit.decode(data)
        s, c = data["scale"], data["column"]
        decoded.append(fit.render(code, s, c))
    terms = fit.prior(raw[0], decoded[0], raw[1], weights)
    cases = {
        name: record(terms, v, a, b, s, c)
        for name, a, b, v in fit.candidates(terms, code, s, c)
    }
    return {
        "layer": i,
        "expert": e,
        "gain": digest(gain),
        "input": list(map(digest, raw)),
        "up": digest(decoded[0]),
        "fixed": fixed.hexdigest(),
        "buffers": buffers,
        "cases": cases,
    }


def run(a):
    torch.set_num_threads(3)
    spec = importlib.util.spec_from_file_location(
        "moments", ev.HERE / check.anchor.MOMENTS
    )
    moments = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(moments)
    parent, source = check.control()
    with a.cache.open("rb") as f:
        ev.check(
            hashlib.file_digest(f, "sha256").hexdigest() == source,
            "Wrong ring-mid file",
        )
    index = json.loads((a.root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    d = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=ev.HERE
        ).strip(),
        "revision": ev.REVISION,
        "cache": source,
        "control": parent["verified"],
        "source": {
            k: hashlib.sha256((ev.HERE / k).read_bytes()).hexdigest()
            for k in check.SOURCES
        },
        "torch": str(torch.__version__),
        "rows": [],
    }
    with safetensors.safe_open(a.cache, framework="pt", device="cpu") as sf:
        for i in range(40):
            row = sample(i, a.root, index, sf, moments)
            check.audit_row(row, i, parent["rows"])
            d["rows"].append(row)
            print("layer", i, flush=True)
    d["verified"] = ev.fingerprint(d)
    summary = check.report(d, True)
    a.folder.mkdir(exist_ok=True, parents=True)
    for stem, data in (("sample", d), ("summary", summary)):
        with (a.folder / (stem + ".json")).open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "folder"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
