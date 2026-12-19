"""Produce two alternative W3 factors on CPU without any activation inputs.

Only metadata goes into the report. Keep factor files with the private cache.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import safetensors.torch
import torch

import expert_moments as fit
import expert_moments_check as check
from expert_moments_check import ev
from role_axis_run import digest, read

SOURCES = (*check.SOURCES, "expert_factors_run.py")
MODES = ("joint", "joint_power")


def base(sf, prefix, e):
    data = {
        k: (sf.get_tensor(prefix + k) if k == "bias" else sf.get_slice(prefix + k)[e])
        for k in ("low", "high", "scale", "column", "bias")
    }
    code = fit.decode(data)
    s, c = data["scale"], data["column"]
    return code, s, c, fit.render(code, s, c)


def update(terms, code, s, c, v):
    column = (c * fit.fit_columns(terms, v)).half()
    z = fit.render(code, s, column)
    joint = (s * fit.fit_blocks(terms, z)).half()
    y = fit.render(code, joint, column)
    power = (joint * fit.fit_row(terms, y, True)).half()
    return {"column": column, "joint": joint, "joint_power": power}


def compare(values, old, witness):
    row = {}
    for name, t in values.items():
        ev.check(
            t.dtype == torch.float16
            and t.shape == old[name].shape
            and torch.isfinite(t).all().item(),
            "Bad factor",
        )
        ref = witness["cases"]["joint" if name == "column" else name][
            "column" if name == "column" else "scale"
        ]
        sample = digest(t[witness["expert"]])
        ev.check(sample == ref, "Different sample")
        row[name] = {
            "input": digest(old[name]),
            "output": digest(t),
            "sample": sample,
            "changed": (old[name].view(torch.int16) != t.view(torch.int16))
            .sum()
            .item(),
        }
    return row


def layer(a, i, sf, index, moments, witness, control):
    start = f"model.language_model.layers.{i}."
    gain = read(a.root, index, start + "mlp_hyper_connection.hc_norm.weight")
    ev.check(digest(gain) == witness["gain"], "Changed RMS gain")
    weights = moments.incoming(gain)
    stem = start + "mlp.experts."
    up, down = (read(a.root, index, stem + k + "_proj") for k in ("gate_up", "down"))
    full = [digest(t) for t in (up, down)]
    ev.check(full == control["weights"], "Changed raw experts")
    s0, c0 = (sf.get_tensor(stem + "down." + k) for k in ("scale", "column"))
    old = {"column": c0, "joint": s0, "joint_power": s0}
    out = {k: torch.empty_like(t) for k, t in old.items()}
    for e in range(256):
        u = base(sf, stem + "up.", e)[3]
        args = base(sf, stem + "down.", e)
        terms = fit.prior(up[e], u, down[e], weights[e])
        values = update(terms, *args)
        for k, t in values.items():
            out[k][e].copy_(t)
        if e == witness["expert"]:
            ev.check(
                digest(u) == witness["up"]
                and digest(args[3]) == witness["cases"]["base"]["down"],
                "Changed W3",
            )
            for k in MODES:
                v = fit.render(args[0], values[k], values["column"])
                ev.check(digest(v) == witness["cases"][k]["down"], "Changed fit")
    return out, {
        "layer": i,
        "weights": full,
        "gain": digest(gain),
        "expert": witness["expert"],
        "values": compare(out, old, witness),
    }


def seal(path, x):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(a):
    os.umask(0o077)
    torch.set_num_threads(3)
    sample = ev.read(a.sample / "sample.json")
    check.report(sample, True)
    ev.check(
        sample["verified"]
        == "5bcbbe439751a0960368f08cc174b19c73b769b0d598c6a5dcbc8d02ea22d750",
        "Changed fit sample",
    )
    d = ev.read(ev.OUT.parent / "h16-allocation" / "weights.json")
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"})
        == "dce990112705ba619b5ba19ef7204693907fc108ec71ad7b095c9d1e42cbafc5",
        "Changed BF16 control",
    )
    spec = importlib.util.spec_from_file_location(
        "moments", ev.HERE / check.anchor.MOMENTS
    )
    moments = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(moments)
    meta = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=ev.HERE
        ).strip(),
        "revision": ev.REVISION,
        "cache": sample["cache"],
        "control": d["verified"],
        "parent": sample["verified"],
        "torch": str(torch.__version__),
        "source": {k: sha(ev.HERE / k) for k in SOURCES},
    }
    index = json.loads((a.root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    ev.check(sha(a.cache) == meta["cache"], "Wrong W3 cache")
    print("W3 verified", flush=True)
    a.private.mkdir(parents=True, exist_ok=True)
    rows = []
    with safetensors.safe_open(a.cache, framework="pt", device="cpu") as sf:
        for i in range(40):
            file = a.private / f"layer{i}.safetensors"
            manifest = file.with_suffix(".json")
            if manifest.exists():
                item = ev.read(manifest)
                row = item["row"]
                ev.check(
                    item["meta"] == meta
                    and item["verified"] == ev.fingerprint(row)
                    and row["layer"] == i
                    and sha(file) == row["file"],
                    "Resume mismatch",
                )
            else:
                t, row = layer(
                    a, i, sf, index, moments, sample["rows"][i], d["rows"][i]
                )
                tmp = file.with_suffix(".tmp")
                safetensors.torch.save_file(t, tmp)
                tmp.replace(file)
                row["file"] = sha(file)
                seal(
                    manifest,
                    {"meta": meta, "row": row, "verified": ev.fingerprint(row)},
                )
            rows.append(row)
            print("layer", i, flush=True)
    a.folder.mkdir(parents=True, exist_ok=True)
    result = {**meta, "rows": rows}
    result["verified"] = ev.fingerprint(result)
    seal(a.folder / "factors.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "private", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("--sample", type=Path, default=check.OUT)
    run(p.parse_args())
