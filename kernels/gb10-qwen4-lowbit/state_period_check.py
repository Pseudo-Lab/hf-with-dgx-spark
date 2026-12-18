"""Recompute timings of private, independent DeltaNet updates and select a period."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import retrieval_check
import summarize

OUTPUT = ev.OUT.parent / "state-period"
LAYERS = 6
STEPS = 12
SLOTS = (2, 5, 8)
BASE = "triton"
PARAMS = {
    f"p{period}w{warps}": (period, warps)
    for warps in (4, 8, 16)
    for period in (1, 2, 3, 4)
}
KEYS = [BASE, *PARAMS]
SOURCES = {
    "state_period_check.py",
    "state_period_run.py",
    "record.py",
    "accuracy.py",
    "retrieval_check.py",
    "evidence.py",
}
BUILDS = (ev.HERE, summarize.ATTN)


def series(extended=False):
    if not extended:
        return STEPS, PARAMS
    # Integer periods on the same fixed number of updates. Keep all
    # launches at 16 warps per block to isolate the write schedule.
    return 48, {f"p{p}w16": (p, 16) for p in (1, 2, 3, 4, 6, 8, 12, 16)}


def order(choices=KEYS):
    # Every candidate appears twice in every position and once in each
    # block, with the second half reversing the entire first traversal.
    keys = choices[::2] + choices[1::2]
    labels = [k for j in range(len(keys)) for k in keys[j:] + keys[:j]]
    return labels + labels[::-1]


def valid(t):
    return type(t) is int and t > 0


def counts(n, steps=STEPS):
    return {
        "bf16": LAYERS * steps * n * 4096,
        "state": LAYERS * n * 32 * 128 * 128,
        "calls": LAYERS * steps,
    }


def sweep(panel, n, *, extended=False):
    steps, params = series(extended)
    keys = [BASE, *params]
    ev.check(
        panel["positions"] == n
        and panel["counts"] == counts(n, steps)
        and set(panel["checks"]) == set(keys)
        and panel["order"] == order(keys)
        and len(panel["ns"]) == len(order(keys))
        and all(valid(t) for t in panel["ns"]),
        "Missing or invalid measurement",
    )
    for value in panel["inputs"].values():
        ev.sha(value)
    ev.check(
        set(panel["inputs"]) == {"qkv", "ab", "initial", "lookup", "codes", "sigmoid"},
        "Lost synthetic inputs",
    )
    ev.sha(panel["reference"]["bf16"])
    ev.sha(panel["reference"]["state"])
    times = {}
    for k in keys:
        row = panel["checks"][k]
        period, warps = params.get(k, (1, None))
        limit = 4 if period <= 4 else 8 if period <= 8 else 16
        symbol = f"batch_delta{warps}" + (f"_l{limit}" if period > 4 else "")
        extra = 0 if k == BASE else 4 + (limit - 1) * LAYERS * n * 32 * 260 * 4
        ev.check(
            row["observed"] == panel["reference"]
            and row["calls"] == ({} if not warps else {symbol: LAYERS * steps})
            and row["commits"] == steps // period
            and row["extra_bytes"] == extra
            and row["matches"] == 2 * len(keys),
            "Timing differs from the checked invocation",
        )
        times[k] = [
            t for arm, t in zip(panel["order"], panel["ns"], strict=True) if arm == k
        ]
    result = {}
    for k, measurements in times.items():
        ns = median(measurements)
        layer_us = ns / (1000 * LAYERS * steps)
        speed = median(times[BASE]) / ns
        result[k] = {
            "layer_us": layer_us,
            "speedup": speed,
            "faster": sum(
                a > b for a, b in zip(times[BASE], measurements, strict=True)
            ),
            "tested": len(measurements),
            "state_writes": panel["checks"][k]["commits"],
            "extra_bytes": panel["checks"][k]["extra_bytes"],
        }
    return result


def select(per_size, params=PARAMS):
    # Each 32-request graph contains four independent eight-row stripes.
    def cost(tag):
        return (per_size["8"][tag]["layer_us"], *params[tag])

    return min(params, key=cost)


def audit(d, root, git, *, extended=False):
    steps, params = series(extended)
    reference = ev.read(root / "lowbit/reference.json")
    retrieval_check.provenance(d, reference, SOURCES, git, builds=BUILDS)
    ev.check(
        d["test"] == "synthetic"
        and valid(d["peak"])
        and len({q["kernel"]["commit"] for q in d["build"].values()}) == 1
        and d["layers"] == LAYERS
        and d["steps"] == steps,
        "Changed workload or build",
    )
    groups = {
        str(n): sweep(sample, n, extended=extended)
        for n, sample in zip(SLOTS, d["groups"], strict=True)
    }
    return {"timings": groups, "selected": select(groups, params)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path)
    p.add_argument("--extended", action="store_true")
    p.add_argument("--inputs", type=Path, default=OUTPUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        a.folder = OUTPUT.parent / "state-horizon" if a.extended else OUTPUT
    out = audit(ev.read(a.folder / "result.json"), a.inputs, a.git, extended=a.extended)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == out, "Wrong state timing summary")
    print("Selected", out["selected"], out["timings"]["8"][out["selected"]])


if __name__ == "__main__":
    main()
