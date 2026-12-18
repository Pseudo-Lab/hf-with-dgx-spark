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


def order():
    # Every candidate appears twice in every position and once in each
    # block, with the second half reversing the entire first traversal.
    keys = KEYS[::2] + KEYS[1::2]
    labels = [k for j in range(len(keys)) for k in keys[j:] + keys[:j]]
    return labels + labels[::-1]


def valid(t):
    return type(t) is int and t > 0


def counts(n):
    return {
        "bf16": LAYERS * STEPS * n * 4096,
        "state": LAYERS * n * 32 * 128 * 128,
        "calls": LAYERS * STEPS,
    }


def sweep(panel, n):
    ev.check(
        panel["positions"] == n
        and panel["counts"] == counts(n)
        and set(panel["checks"]) == set(KEYS)
        and panel["order"] == order()
        and len(panel["ns"]) == len(order())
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
    for k in KEYS:
        row = panel["checks"][k]
        period, warps = PARAMS.get(k, (1, None))
        extra = 0 if k == BASE else 4 + 3 * LAYERS * n * 32 * 260 * 4
        ev.check(
            row["observed"] == panel["reference"]
            and row["calls"]
            == ({} if not warps else {f"batch_delta{warps}": LAYERS * STEPS})
            and row["commits"] == STEPS // period
            and row["extra_bytes"] == extra
            and row["matches"] == 2 * len(KEYS),
            "Timing differs from the checked invocation",
        )
        times[k] = [
            t for arm, t in zip(panel["order"], panel["ns"], strict=True) if arm == k
        ]
    result = {}
    for k, measurements in times.items():
        ns = median(measurements)
        layer_us = ns / (1000 * LAYERS * STEPS)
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


def select(per_size):
    # Each 32-request graph contains four independent eight-row stripes.
    def cost(tag):
        return (per_size["8"][tag]["layer_us"], *PARAMS[tag])

    return min(PARAMS, key=cost)


def audit(d, root, git):
    reference = ev.read(root / "lowbit/reference.json")
    retrieval_check.provenance(d, reference, SOURCES, git, builds=BUILDS)
    ev.check(
        d["test"] == "synthetic"
        and valid(d["peak"])
        and len({q["kernel"]["commit"] for q in d["build"].values()}) == 1
        and d["layers"] == LAYERS
        and d["steps"] == STEPS,
        "Changed workload or build",
    )
    groups = {
        str(n): sweep(sample, n) for n, sample in zip(SLOTS, d["groups"], strict=True)
    }
    return {"timings": groups, "selected": select(groups)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUTPUT)
    p.add_argument("--inputs", type=Path, default=OUTPUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    out = audit(ev.read(a.folder / "result.json"), a.inputs, a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == out, "Wrong state timing summary")
    print("Selected", out["selected"], out["timings"]["8"][out["selected"]])


if __name__ == "__main__":
    main()
