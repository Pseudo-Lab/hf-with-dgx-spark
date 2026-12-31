"""Audit all 1,728 committed prefixes per fresh 32K CLI process."""

import argparse
import json
import math
from pathlib import Path

import cycle_width_check as cycle
import retrieval_check
import search_check
from cycle_width_check import ev

FOLDER = cycle.ROOT.parent / "cycle-startup"
SOURCES = cycle.SOURCES | {
    "cycle_startup_run.py",
    "cycle_startup_check.py",
    "src/preflight.rs",
    "torch-ext/gb10_qwen4_lowbit/preflight_bits.py",
    "torch-ext/gb10_qwen4_lowbit/preflight.py",
    "gb10_memory.py",
    "accuracy.py",
    "generate.py",
    "record.py",
}
WIDTHS = (32, 32, 64, 64, *([128] * 4), *([256] * 4))
ORDER = ("reuse", "share", "device", "device", "share", "reuse")


def details(d, i):
    name = ORDER[i]
    shared = name != "reuse"
    device = name == "device"
    rows = d["graphs"]
    spans = d["times_ns"]
    ev.check(
        type(d["index"]) is int
        and d["index"] == i
        and d["policy"] == name
        and len(rows) == len(WIDTHS)
        and type(d["elapsed_ns"]) is int
        and d["elapsed_ns"] > 0
        and len(spans) == (1 if shared else len(rows))
        and all(type(v) is int and v > 0 for v in spans)
        and sum(spans) < d["elapsed_ns"],
        "Bad startup or timing",
    )
    sizes = {}
    for j, (width, row) in enumerate(zip(WIDTHS, rows, strict=True)):
        ev.check(
            all(type(v) is int for v in row.values())
            and row["commits"] == row["width"] == width
            and row["prefix_sum"] == width * (width + 1) // 2
            and row["forwards"] == 3
            and row["reference_steps"]
            == (width if not shared else 256 if j == 0 else 0)
            and width * ev.V * 2 < row["snapshot_bytes"] < 256 * 2**20,
            "Skipped preflight operation",
        )
        size = row["snapshot_bytes"]
        ev.check(sizes.setdefault(width, size) == size, "Unequal sibling snapshots")
    cycle.preflight(rows)
    queries = sum(w * (w + 1) // 2 for w in WIDTHS)
    ev.check(
        type(d["checks"]) is int
        and d["checks"] == (sum(WIDTHS) if device else 0)
        and type(d["logit_bytes"]) is int
        and d["logit_bytes"] == (2 * queries * ev.V if device else 0),
        "Wrong device payload",
    )
    return {
        "wide": sum(spans) / 1e9,
        "elapsed": d["elapsed_ns"] / 1e9,
        "reference_steps": sum(r["reference_steps"] for r in rows),
        "snapshot_bytes": (sum if shared else max)(r["snapshot_bytes"] for r in rows),
    }


def settings(ref, mode, schedule, policy):
    trace = schedule["trace"]
    pred = ref["proof"]["struct"]
    stats = cycle.dispatch(trace, pred["tokens"], 98, 256)
    _, checked, matched, _ = zip(*trace["history"], strict=True)
    return cycle.profiles.expected(ref, "bf16" if mode == "bf16" else "w3-shared") | {
        "linked_shared": True,
        "linked_rows": "fused",
        "reuse_preflight": True,
        "share_preflight": policy != "reuse",
        "device_preflight": policy == "device",
        "qsa_groups": trace["groups"],
        "paired_steps": trace["paired"],
        "cycle_width": 256,
        "cycles256": stats["long"],
        "periodic_blocks": len(trace["cycles"]),
        "verification_blocks": len(checked),
        "matches": sum(matched),
        "verified_proposals": sum(checked),
    }


def audit(d, ref, previous, mode, i, git):
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    schedule = previous["methods"]["256"]["struct"]
    want = ref["proof"]["struct"]
    ev.check(
        d["mode"] == mode
        and d["cache"] == ref.get("source")
        and d["reference"] == ref["verified"]
        and d["previous"] == previous["verified"]
        and ev.fingerprint(d["args"])
        == ev.fingerprint(settings(ref, mode, schedule, ORDER[i]))
        and d["tokens"] == want["tokens"]
        and d["output"] == want["output"]
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1,
        "Different CLI target or output",
    )
    t = details(d["startup"], i)
    ev.check(
        all(
            type(d[k]) is float and math.isfinite(d[k]) and d[k] > 0
            for k in ("total_seconds", "ttft_seconds", "decode_tok_s")
        )
        and d["ttft_seconds"] + (d["tokens"] - 1) / d["decode_tok_s"]
        <= d["total_seconds"] + 0.00001
        and t["elapsed"] - t["wide"] > d["total_seconds"]
        and type(d["peak"]) is int
        and 0 < d["peak"] < 100 * 2**30,
        "Inconsistent clocks or allocation",
    )
    return t | {"generation": d["total_seconds"], "peak": d["peak"]}


def verify(folder, inputs, git):
    summary = {}
    anchor = None
    for mode in cycle.KEYS:
        ref = cycle.gold(inputs, mode)
        previous = ev.read(inputs / "cycle-width" / (mode + ".json"))
        cycle.audit(previous, ref, mode, git)
        series = {}
        for i, name in enumerate(ORDER):
            d = ev.read(folder / f"{mode}-{i}.json")
            result = audit(d, ref, previous, mode, i, git)
            if anchor is None:
                anchor = d
            ev.check(
                all(d[k] == anchor[k] for k in ("build", "sources")), "Mixed packages"
            )
            series.setdefault(name, []).append(result)
        data = {
            "tokens": ref["proof"]["struct"]["tokens"],
            "commits": sum(WIDTHS),
            "forwards": 3 * len(WIDTHS),
            "logit_elements": sum(w * (w + 1) // 2 for w in WIDTHS) * ev.V,
            "trials": series,
        }
        for key in ("wide", "elapsed", "generation"):
            avg = {n: sum(v[key] for v in seq) / len(seq) for n, seq in series.items()}
            data[key] = {
                "seconds": avg,
                "vs_reuse": avg["reuse"] / avg["device"],
                "vs_share": avg["share"] / avg["device"],
                "paired": [
                    a[key] / b[key]
                    for a, b in zip(series["reuse"], series["device"], strict=True)
                ],
            }
        summary[mode] = data
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    report = verify(a.folder, a.inputs, a.git)
    path = a.folder / "summary.json"
    if a.write:
        with path.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    ev.check(ev.read(path) == report, "Changed startup comparison")
    print(report)
