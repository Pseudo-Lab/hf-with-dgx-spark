"""Validate a controlled expert-reuse sweep on Qwen4 dual-table words."""

import argparse
import re
from pathlib import Path

import evidence as ev
import quint_kernel_check as kernel
import summarize
from evidence import check

OUT = ev.OUT.parent / "quint-reuse"
WINDOWS = (8, 16, 32, 256)
VISITS = 4
CALLS = 32 * VISITS
TRIALS = kernel.core.TRIALS
NAMES = kernel.NAMES
SOURCES = kernel.PROFILE.sources | {"quint_reuse_run.py", "quint_reuse_check.py"}


def rows(window):
    check(type(window) is int and window in WINDOWS, "Bad reuse window")
    count = window // 8
    return [
        j
        for start in range(0, 32, count)
        for _ in range(VISITS)
        for j in range(start, start + count)
    ]


def schedule(index):
    # Rotate which decoder gets the innermost timing pair. Also rotate
    # the window measured first over the 40 layers. Route order is fixed.
    i = index % len(WINDOWS)
    return [
        [w, NAMES[k:] + NAMES[:k] + (NAMES[k:] + NAMES[:k])[::-1]]
        for j, w in enumerate(WINDOWS[i:] + WINDOWS[:i])
        for k in [(index + j) % len(NAMES)]
    ]


def measured(
    trace, index, prior, *, profile=kernel.PROFILE, windows=WINDOWS, plan=schedule
):
    names = profile.order[: len(profile.order) // 2]
    check(
        trace["input"] == prior["input"]
        and trace["projections"] == prior["projections"],
        "Changed input or projection stream",
    )
    check(
        trace["order"] == plan(index)
        and set(trace["windows"]) == {str(w) for w in windows},
        "Missing timing order",
    )
    result = {}
    for w, order in trace["order"]:
        case = trace["windows"][str(w)]
        check(
            case["rows"] == rows(w)
            and set(case["output"]) == set(names)
            and all(
                h == prior["projections"][1]["bf16"] for h in case["output"].values()
            ),
            "Wrong visit order or changed projection output",
        )
        check(case["calls"] == {k: [CALLS, CALLS] for k in names}, "Missing dispatch")
        # Normalize both halves of the mirrored order back to the
        # canonical order. Record raw event durations, not rounded rates.
        us = case["elapsed_ms"]
        check(
            len(us) == TRIALS
            and all(
                len(row) == len(order) and all(ev.finite(x) and x > 0 for x in row)
                for row in us
            ),
            "Invalid event rows",
        )
        cols = [order.index(k) for k in names]
        indices = cols + [-j - 1 for j in cols[::-1]]
        d = {
            "output": case["output"],
            "us": [[row[j] * 1000 / CALLS for j in indices] for row in us],
        }
        result[str(w)] = kernel.core.times(d, profile)
    return result


def choice(totals):
    return min(NAMES[1:], key=lambda name: (totals[name], name))


def summary(groups, before):
    out = {}
    fixed = choice(before)
    for w in WINDOWS:
        key = str(w)
        totals = kernel.core.totals([r[key] for r in groups], kernel.PROFILE)
        best = choice(totals)
        out[key] = {
            "sum_layer_medians_us": totals,
            "best_quint": best,
            "fastest": min(NAMES, key=lambda k: (totals[k], k)),
            "fixed_speed": totals["dual"] / totals[fixed],
            "fixed_vs_best_cost": totals[fixed] / totals[best],
        }
    return {
        "windows": out,
        "fixed_quint": fixed,
        "unique_experts_per_layer": 256,
        "visits": VISITS,
        "calls_per_graph": CALLS,
        "bf16_values_per_mode_window": len(groups) * CALLS * 8 * 2048,
    }


def audit(d, raw, before, git, *, profile=None, compare=measured, reduce=None):
    if profile is None:
        check(
            d["ptx"] == raw["ptx"] and d["warps"] == raw["warps"],
            "Different baseline kernel",
        )
    check(
        d["parent"] == raw["verified"]
        and all(d[k] == raw[k] for k in ("model", "seed", "gpu", "torch", "cuda")),
        "Different model, environment or warp sweep",
    )
    check(
        re.fullmatch("[a-f0-9]{40}", d["revision"])
        and set(d["source"]) == (SOURCES if profile is None else profile.sources)
        and type(d["peak"]) is int
        and d["peak"] > 0
        and len(d["layers"]) == 40
        and d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Changed reuse sweep",
    )
    for name, value in d["source"].items():
        ev.sha(value)
        if profile is None and name in raw["source"]:
            check(value == raw["source"][name], "Changed core implementation")
        if git:
            check(
                value == summarize.historical(d["revision"], ev.HERE / name),
                "Changed source",
            )
    if git:
        check(
            d["ptx"]
            == summarize.historical(d["revision"], ev.HERE / kernel.core.DEVICE),
            "Changed PTX",
        )
    groups = [
        compare(layer, i, ref)
        for i, (layer, ref) in enumerate(zip(d["layers"], raw["layers"], strict=True))
    ]
    if reduce is not None:
        return reduce(groups)
    return summary(groups, before["sum_layer_medians_us"]["1"])


def verify(folder, inputs, git):
    raw, before = kernel.verify(inputs / "quint-kernel", inputs, git)
    out = audit(ev.read(folder / "measure.json"), raw, before, git)
    check(out == ev.read(folder / "summary.json"), "Different reuse totals")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    print(verify(a.folder, a.inputs, a.git))
