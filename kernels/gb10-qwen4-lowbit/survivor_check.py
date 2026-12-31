"""Recompute paired signed Viterbi conversion costs and check the full model."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import expert_cache_check as cache
import retrieval_check
import search_check
import table_fit_check as tables

OUT = ev.OUT.parent / "survivor"
PROFILE = "expert35"
ORDER = "ABBABAAB"
LAYERS = (0, 13, 26, 39)
SHARDS = tables.SLICES
SOURCES = cache.SOURCES | {
    "survivor_check.py",
    "survivor_run.py",
    "table_fit_check.py",
    "lut_run.py",
    "lut_check.py",
}
THREADS = {
    "survivor_exp2": 256,
    "survivor_cyc2": 256,
    "survivor_ple2": 64,
    "survivor_exp3": 128,
    "survivor_cyc3": 256,
    "survivor_ple3": 256,
}


def experiments():
    for layer in LAYERS:
        for part, width in (("up", 2048 * 1024), ("down", 512 * 2048)):
            for bits in (2, 3):
                for mode in ("exp", "cyc"):
                    if f"survivor_{mode}{bits}" in THREADS:
                        yield (mode, bits, layer, part, 8 * width)
    for shard, slot in SHARDS:
        rows = min(tables.CHUNK, tables.BLOCK - slot * tables.CHUNK)
        for bits in (2, 3):
            if f"survivor_ple{bits}" in THREADS:
                yield ("ple", bits, shard, slot, rows * 128)


def paired(samples):
    totals = {}
    for row, expected in zip(samples, experiments(), strict=True):
        mode, bits, _, _, n = expected
        ev.check(row["sample"] == list(expected), "Wrong sample or order")
        key = f"survivor_{mode}{bits}"
        ev.sha(row["source"])
        ev.sha(row["result"])
        for observation, tag in zip(row["times"], ORDER, strict=True):
            elapsed = observation["ns"]
            ev.check(
                observation["arm"] == tag
                and type(elapsed) is int
                and elapsed > 0
                and observation["result"] == row["result"]
                and observation["calls"]
                == ({} if tag == "A" else {key: 4 if mode == "ple" else 8}),
                "Missing launch, wrong queue or different packed bits",
            )
        a, b = (median(i["ns"] for i in row["times"] if i["arm"] == t) for t in "AB")
        z = totals.setdefault(
            key,
            {
                "count": 0,
                "weights": 0,
                "control_ns": 0,
                "candidate_ns": 0,
                "faster": 0,
                "ratios": [],
            },
        )
        z["count"] += 1
        z["weights"] += n
        z["control_ns"] += a
        z["candidate_ns"] += b
        z["faster"] += int(b < a)
        z["ratios"].append(a / b)
    ev.check(totals.keys() == THREADS.keys(), "Missing a kernel")
    for v in totals.values():
        v["speedup"] = v["control_ns"] / v["candidate_ns"]
    return totals


def verify_model(d, root, git, *, sources=SOURCES, order=ORDER):
    ref = ev.read(root / "expert-cache" / PROFILE / "direct.json")
    refs = cache.model.references(root, git)
    target = cache.target(refs, root / "expert-widths", PROFILE, git)
    cache.verify(ref, refs, PROFILE, "direct", target, cache.stock(root), git)
    retrieval_check.provenance(d, ref, sources, git, builds=search_check.BUILDS)
    ev.check(
        len({meta["kernel"]["commit"] for meta in d["build"].values()}) == 1
        and d["profile"] == PROFILE
        and d["control"] == ref["verified"]
        and d["threads"] == THREADS
        and d["order"] == order
        and d["mask"] == ref["mask"]
        and d["cache"] == ref["cache"]
        and d["compared_bytes"] == ref["portable_bytes"]
        and d["layers"] == 40
        and d["restored"] == ref["restored"]
        and d["traces"] == target["traces"]
        and d["config"] == ref["run"]["policy"]
        and d["settings"] == ref["run"]["model"]["settings"]
        and d["after"] == d["restored"]
        and type(d["load_ns"]) is int
        and d["load_ns"] > 0
        and type(d["peak"]) is int
        and d["peak"] >= ref["portable_bytes"],
        "Different weights, runner, reference or generated outputs",
    )
    plan = refs["plans"]["plans"][PROFILE]["stats"]["p4_counts"]
    batches = sum((256 - p + 7) // 8 for p in plan)
    # Qualification can exercise both paths in addition to actual conversion.
    minimum = {
        "survivor_cyc3": 8 * batches,
        "survivor_ple3": 128 * ((tables.BLOCK + tables.CHUNK - 1) // tables.CHUNK) * 4,
    }
    ev.check(
        set(d["calls"]) <= set(THREADS)
        and all(type(n) is int and n > 0 for n in d["calls"].values())
        and all(d["calls"].get(k, 0) >= n for k, n in minimum.items() if k in THREADS),
        "Missing full conversion kernels",
    )
    count = 0
    for key, (n, _) in ev.CASES.items():
        trace = d["traces"][key]
        ev.check(
            trace["shape"] == [128, ev.V] and len(trace["output"]) == 128,
            "Wrong output extent",
        )
        count += ev.cache_size(trace["cache"], n + 127)
    return {
        "baseline_ns": ref["load_ns"],
        "candidate_ns": d["load_ns"],
        "speedup": ref["load_ns"] / d["load_ns"],
        "logits": 256 * ev.V,
        "cache_elements": count,
        "tensor_bytes": d["compared_bytes"],
        "calls": d["calls"],
    }


def compare(d, root, git):
    return {"total": verify_model(d, root, git), "paired": paired(d["samples"])}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    summary = compare(ev.read(a.folder / "result.json"), a.inputs, a.git)
    payload = json.dumps(summary, sort_keys=True, allow_nan=False, indent=2) + "\n"
    target = a.folder / "summary.json"
    if a.write:
        target.write_text(payload)
    ev.check(target.read_bytes() == payload.encode(), "Different conversion summary")
    print(summary["total"])
