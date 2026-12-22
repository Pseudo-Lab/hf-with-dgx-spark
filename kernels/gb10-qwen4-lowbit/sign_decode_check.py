"""Audit single-position sign decoding against the same 256 Qwen4 experts."""

import argparse
import json
import re
from itertools import permutations
from pathlib import Path
from statistics import mean, median

import evidence as ev
import summarize
import walsh_grid_check as grid

ROOT = ev.OUT.parent
KERNEL = "8681730d0f4a0a2089d3bed38e7ff4aad477acf3"
PTX = "31f9ae8a0acae3571e85dc584ad0f3478c85e13e5de9a54670a50767712c2b2d"
PANEL = "9ab03b7593240d0ca05fa5892c077dd414d1f78909e21fdd1e12e8a8223db290"
LAYERS = (1, 4, 8, 10, 12, 14, 18, 24, 28, 30, 34, 36)
POLICIES = ("canonical", "stream", "token")
GROUPS = 32
ORDERS = tuple(permutations(POLICIES)) * 4
SOURCES = (
    "sign_decode_eval.py",
    "sign_decode_check.py",
    "nested_run.py",
    "evidence.py",
)
SEED = 71413


def inputs(root, git=False):
    fit = ev.read(root / "walsh-grid/fit.json")
    grid.audit(fit, grid.references(root, git=git), git=git)
    model = ev.read(root / "pair-model/model2.json")
    ev.check(
        model.pop("verified") == ev.fingerprint(model) == PANEL,
        "Different original matrices",
    )
    return fit, {(r["layer"], r["side"]): r["input"] for r in model["matrices"]}


def symbol(bits, side, policy):
    suffix = {"canonical": "", "stream": "_stream", "token": "_token"}[policy]
    return f"sign128_{8 * bits + 7}{suffix}_" + ("up" if side == "gate_up" else "down")


def case(row, key, weights):
    layer, side, bits = key
    m, k = grid.GEOMETRY[side]
    ev.check(
        (row["layer"], row["side"], row["bits"]) == key
        and row["input"] == weights[layer, side + "_proj"]
        and row["weights_bytes"] == 256 * m * k * (8 * bits + 7) // 64
        and row["table_bytes"] == 2048
        and row["groups"] == GROUPS
        and row["reference_values"] == 256 * m,
        "Changed weights, side or layout",
    )
    for field in ("activations", "routing", "reference", "canonical", "words"):
        ev.sha(row[field])
    ev.check(set(row["results"]) == set(POLICIES), "Missing implementation")
    times = []
    for policy in POLICIES:
        rec = row["results"][policy]
        ev.check(
            rec["entry"] == symbol(bits, side, policy)
            and rec["calls"] == GROUPS
            and rec["checks"] == [row["reference"]] * 3
            and len(rec["ns"]) == len(ORDERS)
            and all(type(t) is int and t > 0 for t in rec["ns"]),
            "Invalid route, output or timing",
        )
        times.append(median(rec["ns"]) / (1000 * GROUPS))
    return times


def summary(data, fit, weights, git=False):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Changed record",
    )
    ev.check(
        data["revision"] == ev.REVISION
        and data["kernel"] == KERNEL
        and data["ptx"] == PTX
        and data["fit"] == fit["verified"]
        and data["device"] == "NVIDIA GB10"
        and data["sm"] == [12, 1]
        and data["l2_bytes"] == 24 * 2**20
        and data["seed"] == SEED
        and data["order"] == [list(x) for x in ORDERS],
        "Wrong protocol or device",
    )
    rev = data["driver"]
    ev.check(
        re.fullmatch("[a-f0-9]{40}", rev) and set(data["sources"]) == set(SOURCES),
        "Missing driver",
    )
    for name, h in data["sources"].items():
        ev.sha(h)
        if git:
            ev.check(summarize.historical(rev, ev.HERE / name) == h, "Changed source")
    if git:
        ev.check(
            summarize.historical(
                KERNEL, ev.HERE / "torch-ext/gb10_qwen4_lowbit/device.ptx"
            )
            == PTX,
            "Changed PTX",
        )
    out = {}
    groups = {}
    rows = iter(data["rows"])
    ev.check(len(data["rows"]) == len(LAYERS) * 4, "Incomplete layer sweep")
    for i, layer in enumerate(LAYERS):
        for side in grid.GEOMETRY:
            prior = None
            for bits in (3, 2) if i % 2 else (2, 3):
                row = next(rows)
                times = case(row, (layer, side, bits), weights)
                fixed = row["routing"], row["activations"]
                ev.check(
                    prior is None or fixed == prior, "Different inputs across widths"
                )
                prior = fixed
                groups.setdefault(f"{side}{bits}", []).append(times)
    for name, g in groups.items():
        a, b, c = map(mean, zip(*g, strict=True))
        out[name] = {
            "mean_us": dict(zip(POLICIES, (a, b, c), strict=True)),
            "by_layer_us": g,
            "base_ratio": a / c,
            "stream_ratio": b / c,
            "wins": sum(z < x for x, y, z in g),
            "best": sum(z < min(x, y) for x, y, z in g),
            "paired_range": [min(x / z for x, y, z in g), max(x / z for x, y, z in g)],
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ROOT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    folder = a.inputs / "sign-decode"
    stats = summary(ev.read(folder / "run.json"), *inputs(a.inputs, a.git), git=a.git)
    path = folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == stats, "Stale decoder measurements")
    for k, row in stats.items():
        print(k, row["mean_us"], row["wins"], row["best"])


if __name__ == "__main__":
    main()
