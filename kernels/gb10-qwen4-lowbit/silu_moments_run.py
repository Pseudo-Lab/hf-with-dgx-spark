"""Measure nonlinear moment fits on a pinned cyclic W3 panel, without examples."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import safetensors
import torch

import expert_moments as fit
import expert_moments_run as base
import silu_moments as nonlinear
import silu_moments_check as check
from role_axis_run import digest, read
from silu_moments_check import ev


def sample(root, index, sf, anchor):
    i, e = anchor["layer"], anchor["expert"]
    key = f"model.language_model.layers.{i}."
    gain = read(root, index, key + "mlp_hyper_connection.hc_norm.weight")
    ev.check(digest(gain) == anchor["gain"], "Different RMS scales")
    raw, values = [], []
    for j, (name, part) in enumerate((("gate_up", "up"), ("down", "down"))):
        v = read(root, index, key + "mlp.experts." + name + "_proj", e)[0]
        ev.check(digest(v) == anchor["input"][j], "Different BF16 expert")
        raw.append(v)
        prefix = key + "mlp.experts." + part + "."
        data = {
            k: (
                sf.get_tensor(prefix + k)
                if k == "bias"
                else sf.get_slice(prefix + k)[e]
            ).clone()
            for k in ("low", "high", "bias", "column", "scale")
        }
        ev.check(
            {k: digest(buf) for k, buf in data.items()} == anchor["buffers"][j],
            "Changed W3 buffers",
        )
        code = fit.decode(data)
        s, c = data["scale"], data["column"]
        values.append(fit.render(code, s, c))
    ev.check(digest(values[0]) == anchor["up"], "Different gate")
    scales = nonlinear.incoming(gain)
    # Match the linear prior's FP32 ordering exactly.
    relative = (1 + gain.float().view(4, 2048)).square().sum(0).sqrt()
    relative = (relative / relative.square().mean().sqrt().clamp_min(1e-20)).clamp(
        1 / 16, 16
    )
    linear = fit.prior(raw[0], values[0], raw[1], relative)
    fits = {
        k: (a, b, v)
        for k, a, b, v in fit.candidates(linear, code, s, c)
        if k in check.ANCHORS
    }
    terms = nonlinear.prior(raw[0], values[0], raw[1], scales)
    fits["silu"] = nonlinear.joint(terms, code, s, c)
    fits["silu3"] = nonlinear.joint(terms, code, s, c, cycles=3)
    fits["linear3"] = nonlinear.joint(linear, code, s, c, cycles=3)
    # Re-evaluate every rounded candidate at twice the polynomial degree
    # with a higher-order quadrature, independent of the scale fit.
    fine = nonlinear.prior(raw[0], values[0], raw[1], scales, degree=32, nodes=112)
    rows = {}
    for key, (a, b, v) in fits.items():
        record = base.record(fine, v, a, b, s, c)
        record["coarse"] = [x.sum().item() for x in fit.energy(terms, v)]
        rows[key] = record
    norms = (raw[0][:512].double() * scales).norm(dim=1)
    return {
        "layer": i,
        "expert": e,
        "sigma": [x.item() for x in (norms.min(), norms.median(), norms.max())],
        "cases": rows,
    }


def run(a):
    torch.set_num_threads(3)
    parent = check.read_anchor(a.panels, True)
    with a.cache.open("rb") as f:
        ev.check(
            hashlib.file_digest(f, "sha256").hexdigest() == parent["cache"],
            "Different W3 cache",
        )
    index = json.loads((a.root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    d = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=ev.HERE
        ).strip(),
        "revision": ev.REVISION,
        "parent": parent["verified"],
        "cache": parent["cache"],
        "torch": str(torch.__version__),
        "source": {
            k: hashlib.sha256((ev.HERE / k).read_bytes()).hexdigest()
            for k in check.SOURCES
        },
        "fit": [16, 64],
        "score": [32, 112],
        "rows": [],
    }
    with safetensors.safe_open(a.cache, framework="pt", device="cpu") as sf:
        for anchor in parent["rows"]:
            rec = sample(a.root, index, sf, anchor)
            check.audit(rec, anchor)
            d["rows"].append(rec)
            print("layer", rec["layer"], rec["sigma"], flush=True)
    d["verified"] = ev.fingerprint(d)
    summary = check.report(d, parent, True)
    a.folder.mkdir(exist_ok=True, parents=True)
    for stem, data in (("sample", d), ("summary", summary)):
        with (a.folder / (stem + ".json")).open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "panels", "folder"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
