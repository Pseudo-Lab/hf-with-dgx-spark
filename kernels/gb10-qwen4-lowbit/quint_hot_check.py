"""Vary immediate reuse of eight experts while keeping each graph at 128 calls."""

import argparse
import statistics
from dataclasses import replace
from pathlib import Path

import evidence as ev
import quint_digits_check as digits
import quint_reuse_check as reuse
from evidence import check

OUT = ev.OUT.parent / "quint-hot"
NAMES = ["q48", "q48_digits"]
RUNS = (1, 2, 4, 8, 16, 32, 64, 128)
PROFILE = replace(
    digits.PROFILE,
    order=NAMES + NAMES[::-1],
    sources=digits.PROFILE.sources | {"quint_hot_check.py"},
    warps={n: [4, 8] for n in NAMES},
)


def batches(length):
    check(type(length) is int and length in RUNS, "Invalid reuse length")
    return max(1, length // 4)


def trials(length):
    return max(3, (9 + batches(length) - 1) // batches(length))


def indices(layer, length):
    """Cover all 32 groups, with equal multiplicity and offset rotated by layer."""
    total = batches(length) * reuse.CALLS
    flat = [(j // length + 7 * layer) % 32 for j in range(total)]
    return [flat[j : j + reuse.CALLS] for j in range(0, total, reuse.CALLS)]


def schedule(layer):
    # Rotate which run length is measured first and mirror the kernel order.
    offset = layer % len(RUNS)
    order = RUNS[offset:] + RUNS[:offset]
    return [
        [r, (NAMES if (layer // len(RUNS) + j) % 2 == 0 else NAMES[::-1])]
        for j, r in enumerate(order)
    ]


def mirror(pair, i):
    order = pair if i % 2 == 0 else pair[::-1]
    return order + order[::-1]


def times(case, layer, r, order, goal):
    check(
        case["schedule"] == ev.fingerprint(indices(layer, r))
        and case["output"] == dict.fromkeys(NAMES, goal)
        and case["calls"] == {k: [reuse.CALLS] * 2 for k in NAMES},
        "Wrong routes, code or BF16 outputs",
    )
    elapsed = case["elapsed_ms"]
    check(len(elapsed) == batches(r), "Wrong coverage")
    # Within a pass, average a mirrored pair then take its median
    # across trials. Equal-weight disjoint sets of expert groups.
    values = {name: [] for name in NAMES}
    for p, rows in enumerate(elapsed):
        check(
            len(rows) == trials(r)
            and all(
                len(row) == 4
                and all(type(t) in (float, int) and ev.finite(t) and t > 0 for t in row)
                for row in rows
            ),
            "Invalid graph timings",
        )
        for name in NAMES:
            samples = []
            for t, row in enumerate(rows):
                a = mirror(order, t + p).index(name)
                samples.append((row[a] + row[-1 - a]) * 500 / reuse.CALLS)
            values[name].append(statistics.median(samples))
    return {k: statistics.mean(v) for k, v in values.items()}


def measured(trace, index, prior):
    check(
        trace["input"] == prior["input"]
        and trace["projections"] == prior["projections"],
        "Changed activations or weights",
    )
    check(
        trace["order"] == schedule(index)
        and set(trace["windows"]) == set(map(str, RUNS)),
        "Incomplete or reordered sweep",
    )
    return {
        str(r): times(
            trace["windows"][str(r)], index, r, modes, prior["projections"][1]["bf16"]
        )
        for r, modes in trace["order"]
    }


def summary(groups):
    check(len(groups) == 40, "Require all layers")
    result = {}
    for r in RUNS:
        scores = [g[str(r)] for g in groups]
        first, second = NAMES
        a, b = [sum(s[k] for s in scores) for k in NAMES]
        change = [s[first] / s[second] for s in scores]
        result[str(r)] = {
            "mean_panel_sum_us": {first: a, second: b},
            "speed": a / b,
            "wins": sum(x > 1 for x in change),
            "layer_median": statistics.median(change),
            "range": [min(change), max(change)],
            "graphs_per_layer": batches(r),
            "trials": trials(r),
            "visits_per_expert": max(4, r),
            "bf16_values_per_mode": 40 * batches(r) * reuse.CALLS * 8 * 2048,
        }
    return result


def audit(d, raw, before, git):
    check(
        d["ptx"] == PROFILE.ptx and d["warps"] == PROFILE.warps,
        "Wrong kernel or launch geometry",
    )
    changed = {k for k in raw["source"] if raw["source"][k] != d["source"].get(k)}
    check(changed == digits.CHANGED, "Changed expert kernel inputs")
    return reuse.audit(
        d, raw, before, git, profile=PROFILE, compare=measured, reduce=summary
    )


def verify(folder, inputs, git):
    raw, before = reuse.kernel.verify(inputs / "quint-kernel", inputs, git)
    result = audit(ev.read(folder / "measure.json"), raw, before, git)
    check(result == ev.read(folder / "summary.json"), "Changed reuse sensitivity")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    print(
        {k: round(v["speed"], 4) for k, v in verify(a.folder, a.inputs, a.git).items()}
    )
