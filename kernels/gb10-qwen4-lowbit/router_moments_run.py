"""Fit using only weights, then evaluate all candidates on independent synthetic streams."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import safetensors
import torch

import expert_moments as fit
import router_moments as model
import router_moments_check as check
import silu_moments as nonlinear
from role_axis_run import digest, read
from router_moments_check import ev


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
    router = read(root, index, key + "mlp.gate.weight")
    ev.check(
        router.shape == (256, 2048) and router.dtype == torch.bfloat16,
        "Invalid router weights",
    )
    axis, ratio = model.geometry(router, relative, e)
    profile = model.selection(ratio)
    conditional = model.prior(raw[0], values[0], raw[1], relative, axis, *profile[1:])
    fits["routed"] = next(
        (a, b, v)
        for k, a, b, v in fit.candidates(conditional, code, s, c)
        if k == "joint"
    )
    table = {}
    for name, (a, b, v) in fits.items():
        terms = [x.sum().item() for x in fit.energy(conditional, v)]
        table[name] = {
            "terms": terms,
            "scale": digest(a),
            "column": digest(b),
            "down": digest(v),
        }
    # No fitting below this line. All candidates receive the same hidden
    # vectors. The real router is evaluated in FP32, separate from the
    # distributional approximation used for fitting.
    observations = [
        evaluate(check.seed(i, k), e, scales, router, raw, values[0], fits)
        for k in range(check.REPEATS)
    ]
    return {
        "layer": i,
        "expert": e,
        "router": digest(router),
        "ratio": ratio,
        "model": profile,
        "cases": table,
        "observations": observations,
    }


def evaluate(seed, expert, scale, router, raw, approx, fits):
    rng = torch.Generator().manual_seed(seed)

    def launch(x, w):
        return x @ w.float().T

    def activate(x, w):
        a, b = launch(x, w).chunk(2, 1)
        return torch.nn.functional.silu(a) * b

    n = check.DRAWS
    x = torch.randn((n, 2048), generator=rng) * scale.float()
    logits = launch(x, router)
    scores, ids = torch.topk(logits, 8)
    selected, rank = torch.where(ids == expert)
    count = selected.numel()
    prob = scores.softmax(-1)[selected, rank].double()
    u = torch.cat((x[::32], x[selected]), 0)
    h = activate(u, raw[0])
    target = launch(h, raw[1])
    test = activate(u, approx)

    def effects(v):
        row = v.double().square().sum(1)
        plain, hit = row.split((n // 32, count))
        return [
            plain.sum().item(),
            hit.sum().item(),
            (hit * prob.square()).sum().item(),
        ]

    return {
        "seed": seed,
        "count": count,
        "routes": digest(selected),
        "input": digest(x),
        "energy": effects(target),
        "errors": {
            k: effects(target - launch(test, v)) for k, (_, _, v) in fits.items()
        },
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
        "protocol": check.policy(),
        "rows": [],
    }
    with safetensors.safe_open(a.cache, framework="pt", device="cpu") as sf:
        for anchor in parent["rows"]:
            rec = sample(a.root, index, sf, anchor)
            check.audit(rec, anchor)
            d["rows"].append(rec)
            print(
                "layer",
                rec["layer"],
                rec["ratio"],
                [s["count"] for s in rec["observations"]],
                flush=True,
            )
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
