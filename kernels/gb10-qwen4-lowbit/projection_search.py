"""Audit two SM121 projection sweeps. Selection here is exploratory."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from statistics import geometric_mean, median

import evidence as ev
from evidence import check
from projection_sweeps import run

OUT = ev.OUT.parent / "projection-search"
META = "b8a4ae604c5f1fd600c04b1cca22b3e6f56f353c9c8e2cc92611bc18842b8b52"
WEIGHTS = "8dd736969b3c90edb6129facf0e4de4e4d227e5098dbea0b1d16ab2395deca8a"
TRAIN = {"qkv": [0, 1, 2, 4], "query": [3, 7, 11, 15], "out": [0, 1, 3, 4]}
TEST = {"qkv": [34, 36, 37, 38], "query": [27, 31, 35, 39], "out": [34, 35, 36, 38]}
WIDTHS = (1, 2, 4, 6, 8)
SIZES = {"up": [256, 1024, 2048], "down": [256, 2048, 512]}
PROFILES = {
    1: ("single",),
    8: ("near",),
    256: ("spread",),
    1024: ("spread", "common", "random"),
}
LAYERS = {"qkv": 30, "query": 10, "out": 40}
PTX = "torch-ext/gb10_qwen4_lowbit/device.ptx"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def baseline(git):
    if git:
        blob = subprocess.check_output(
            ["git", "-C", ev.ROOT, "show", f"{run.REV}:kernels/{ev.HERE.name}/{PTX}"]
        )
        check(sha(blob) == run.BASE, "Different pinned PTX")
    return {k: ev.read(run.HERE / (k + ".json")) for k in run.MODULES}


def read(folder, git):
    meta = ev.read(folder / "build.json")
    check(
        ev.fingerprint(meta) == META
        and meta["commit"] == run.REV
        and meta["revision"] == ev.REVISION
        and meta["ptx"] == run.BASE,
        "Different experiment",
    )
    for file, value in meta["replay"].items():
        check(run.sha(run.HERE / file) == value, "Replay source changed")
    plans = baseline(git)
    data = {}
    for kind, module in run.MODULES.items():
        lock = meta["original"][kind]
        check(
            (lock[PTX], lock["src/device.rs"]) == run.EXPECTED[kind]
            and [lock["plans.json"], lock["src/" + module + ".rs"]]
            == run.INPUTS[kind]
            == [
                run.sha(run.HERE / (kind + ".json")),
                run.sha(run.HERE / (module + ".rs")),
            ],
            "Pilot sources do not match",
        )
        log = folder / (kind + ".txt")
        check(
            run.sha(log) == lock["memcheck.log"]
            and log.read_text().splitlines()[-2:]
            == ["done", "========= ERROR SUMMARY: 0 errors"],
            "Missing memcheck",
        )
        for key, name in [(kind, "timing.json")] + (
            [("sizes", "sizes.json")] if kind == "expert" else []
        ):
            data[key] = ev.read(folder / (key + ".json"))
            check(
                sha(json.dumps(data[key], allow_nan=False).encode()) == lock[name],
                "Timing or size record differs",
            )
    return plans, data


def samples(row, keys, n, unit="us"):
    check(set(row) == keys, "Incomplete launch grid")
    med = {}
    for name, r in row.items():
        check(
            set(r) == {"local", "regs", unit}
            and type(r["regs"]) is int
            and 0 < r["regs"] <= 255
            and type(r["local"]) is int
            and r["local"] >= 0,
            "Invalid function attributes",
        )
        a = r[unit]
        check(
            type(a) is list and len(a) == n and all(ev.finite(v) and v > 0 for v in a),
            "Invalid event times",
        )
        med[name] = median(a)
    return med


def paired(row, base, opt, unit="us"):
    a, b = (row[i][unit] for i in (base, opt))
    x, y = median(a), median(b)
    factor = 1000 if unit == "ms" else 1
    return {
        "old_us": x * factor,
        "new_us": y * factor,
        "ratio": x / y,
        "wins": sum(t > s for t, s in zip(a, b, strict=True)),
    }


def storage(z, dims):
    n = math.prod(dims)
    count = z["literal_lanes"]
    check(
        z["shape"] == dims
        and all(type(z[k]) is int for k in ("old", "new", "literal_lanes"))
        and 0 <= count <= n // 64,
        "Invalid expert tile shape",
    )
    extra = z["old"] - n // 64 * 92
    check(
        extra % 64 == 0
        and 0 <= extra <= n
        and z["new"] == n * 3 // 2 + n // 2048 * 8 + 64 * count,
        "Inconsistent resident bytes",
    )
    return {
        "bits_old": z["old"] * 8 / n,
        "bits_new": z["new"] * 8 / n,
        "extra_bytes": z["new"] - z["old"],
        "growth": z["new"] / z["old"] - 1,
    }


def expert(raw, sizes, plans):
    tags = {f"{i}-{side}": d for i in (5, 31) for side, d in SIZES.items()}
    check(len(plans) == 20 and set(sizes) == set(tags), "Missing expert case")
    sizes = {key: storage(sizes[key], dims) for key, dims in tags.items()}
    med = {}
    for tag in tags:
        for n, profiles in PROFILES.items():
            names = {"original"} | {
                f"{i}-{w}"
                for i, z in enumerate(plans)
                if z[-1] == (n > 8)
                for w in (2, 4, 8)
            }
            for profile in profiles:
                key = f"{tag}-{n}-{profile}"
                check(key in raw, "Missing routing profile")
                med[key] = samples(raw[key], names, 9, "ms")
    check(set(med) == set(raw), "Extra routing profile")
    groups = {}
    for side in SIZES:
        for label, broad in [("small", False), ("wide", True)]:
            routes = [
                f"{side}-{n}-{p}"
                for n, profiles in PROFILES.items()
                if (n > 8) == broad
                for p in profiles
            ]

            def ratios(layer, routes):
                rows = [med[f"{layer}-{r}"] for r in routes]
                return {
                    k: geometric_mean(x["original"] / x[k] for x in rows)
                    for k in rows[0]
                    if k != "original"
                }

            first = ratios(5, routes)
            opt = max(first, key=first.get)
            other = ratios(31, routes)
            scores = {r: paired(raw[f"31-{r}"], "original", opt, "ms") for r in routes}
            groups[side + "-" + label] = {
                "choice": opt,
                "fit": first[opt],
                "test": other[opt],
                "best_alternative": max(other.values()),
                "held": scores,
            }
    return {"storage": sizes, "groups": groups, "launches": sum(map(len, med.values()))}


def check_weights(d):
    check(
        d["train"] == TRAIN
        and d["test"] == TEST
        and len(d["weights"]) == 32
        and ev.fingerprint(d["weights"]) == WEIGHTS,
        "Different layers or weights",
    )


def decide(d, plans, mode, width):
    tag = f"{mode}-{width}"
    k = 4096 if mode == "out" else 2048
    names = {"base"} | {
        f"{i}-{w}"
        for i, z in enumerate(plans)
        if z[:2] == [k, width]
        for w in (1, 2, 4, 8)
    }
    fit = d["fit"][tag]
    rates = samples(fit, names, 9)
    candidates = [s for s in rates if s != "base" and fit[s]["local"] == 0]
    check(bool(candidates), "No available variant")
    opt = min(candidates, key=rates.get)
    check(d["choices"][tag] == opt, "Choice changed after testing")
    held = d["holdout"][tag]
    samples(held, {"base", opt}, 25)
    for key in held:
        check(
            all(fit[key][m] == held[key][m] for m in ("regs", "local")),
            "Function attributes changed",
        )
    test = paired(held, "base", opt)
    train = rates["base"] / rates[opt]
    keep = bool(
        width > 1 and train >= 1.025 and test["ratio"] > 1 and test["wins"] >= 17
    )
    return {"choice": opt, "fit": train, **test, "keep": keep}


def width_hist(parent):
    mtp = ev.read(parent / "basalt-dense/mtp.json")
    data = mtp["checked"]["periodic128"]
    hist = [
        sum(data[key]["widths"][str(w)][0] for key in ("conv", "prose"))
        for w in range(2, 9)
    ]
    check(hist == [388, 222, 112, 71, 43, 21, 33], "Changed verifier widths")
    return {d: sum(x for i, x in enumerate(hist, 2) if i + i % 2 == d) for d in WIDTHS}


def attention(raw, plans, parent):
    check_weights(raw)
    tags = {f"{mode}-{width}" for mode in TRAIN for width in WIDTHS}
    check(
        len(plans) == 112
        and all(set(raw[k]) == tags for k in ("choices", "fit", "holdout")),
        "Missing attention target",
    )
    hist = width_hist(parent)
    summary = {}
    selected = {}
    before = after = 0.0
    changed = calls = 0
    for mode, mult in LAYERS.items():
        for width in WIDTHS:
            row = decide(raw, plans, mode, width)
            cnt = mult * hist[width]
            if row["keep"]:
                i, w = row["choice"].split("-")
                name = "joint" if mode == "qkv" else mode
                selected[f"{name}_{width}"] = [f"narrow_bf_{i}", int(w)]
                changed += cnt
            summary[f"{mode}-{width}"] = row | {"calls": cnt}
            before += cnt * row["old_us"]
            after += cnt * (row["new_us"] if row["keep"] else row["old_us"])
            calls += cnt
    return {
        "rows": summary,
        "fit_cases": sum(map(len, raw["fit"].values())),
        "plan": selected,
        "estimated": {
            "old_us": before,
            "new_us": after,
            "ratio": before / after,
            "calls": calls,
            "changed": changed,
        },
    }


def summarize(data, plans, parent):
    return {
        "expert": expert(data["expert"], data["sizes"], plans["expert"]),
        "attention": attention(data["attention"], plans["attention"], parent),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument(
        "--rerun",
        nargs=2,
        metavar=("EXPERT", "ATTENTION"),
        type=Path,
        help="Summarize independent timings. Does not certify the published run.",
    )
    args = p.parse_args()
    if args.rerun:
        exp, att = args.rerun
        data = {
            "expert": ev.read(exp / "timing.json"),
            "sizes": ev.read(exp / "sizes.json"),
            "attention": ev.read(att / "timing.json"),
        }
        print(
            json.dumps(
                summarize(data, baseline(args.git), args.folder.parent),
                indent=2,
                allow_nan=False,
            )
        )
        return
    plans, data = read(args.folder, args.git)
    summary = summarize(data, plans, args.folder.parent)
    path = args.folder / "summary.json"
    if args.write:
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    check(
        ev.fingerprint(ev.read(path)) == ev.fingerprint(summary),
        "Recompute projection summary",
    )
    print(
        summary["expert"]["launches"],
        summary["attention"]["fit_cases"],
        summary["attention"]["estimated"],
    )


if __name__ == "__main__":
    main()
