"""Replay actual W3 routing with synthetic inputs and identical dual-table expert weights."""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import evidence as ev
import quint_digits_check as digits
import quint_pairs_check as pairs
import quint_reuse_check as reuse
import route_pressure_check as rt
from evidence import check

OUT = ev.OUT.parent / "quint-trace"
SHA = "0f5d85b5b2d9cff69fa712366382785e9f2628cc566df072a351614e7d887c03"
NAMES = pairs.NAMES
SIZES = (128, 127)
STEPS = 511
SLOTS = 32
ORDERS = ("natural", "permuted")
PROFILE = replace(
    pairs.PROFILE,
    sources=pairs.PROFILE.sources | {"quint_trace_check.py", "route_pressure_check.py"},
)


def read():
    data = (rt.OUT / "routes.bin").read_bytes()
    check(
        hashlib.sha256(data).hexdigest() == SHA and len(data) == STEPS * 40 * SLOTS * 8,
        "Unexpected W3 labels",
    )
    check(
        (rt.OUT / "masks.bin").read_bytes() == b"\xff" * (STEPS * 40 * 4),
        "Inactive W3 request",
    )
    return data


def blocks(layer):
    check(type(layer) is int and 0 <= layer < 40, "Invalid layer")
    # A different first slot per layer. Never connect the end of one request to the next.
    return [
        ((j + 7 * layer) % SLOTS, t, min(STEPS - t, 128))
        for j in range(SLOTS)
        for t in range(0, STEPS, 128)
    ]


def sequence(layer, index):
    return ORDERS if (layer + index) % 2 == 0 else ORDERS[::-1]


def permutation(layout, length):
    check(
        length in SIZES and type(length) is int and layout in ORDERS, "Invalid window"
    )
    if layout == "natural":
        return list(range(length))
    # 37 is coprime to both 127 and 128.
    return [(i * 37 + 11) % length for i in range(length)]


def order(layer, j, layout):
    shift = (j + layer + 3 * ORDERS.index(layout)) % len(NAMES)
    a = NAMES[shift:] + NAMES[:shift]
    return a + a[::-1]


def schedule(layer):
    return [
        [slot, start, n, list(sequence(layer, j))]
        for j, (slot, start, n) in enumerate(blocks(layer))
    ]


def fingerprint(layer):
    return ev.fingerprint(
        {
            "windows": schedule(layer),
            "names": [
                [order(layer, j, key) for key in sequence(layer, j)]
                for j in range(len(blocks(layer)))
            ],
            "indices": [permutation(k, n) for k in ORDERS for n in SIZES],
        }
    )


def measured(trace, index, prior):
    check(
        trace["input"] == prior["input"]
        and trace["projections"] == prior["projections"],
        "Different inputs or projections",
    )
    check(trace["order"] == schedule(index), "Wrong stream order")
    d = trace["windows"]
    ev.sha(d["reference"])
    check(
        d["reference"] != "0" * 64
        and d["same"] == dict.fromkeys(NAMES, d["reference"]),
        "Changed reference",
    )
    check(
        d["routes"] == SHA
        and d["schedule"] == fingerprint(index)
        and d["calls"] == {str(n): {key: [n, n] for key in NAMES} for n in SIZES},
        "Changed labels or replay",
    )
    sums = {k: dict.fromkeys(NAMES, 0.0) for k in ORDERS}
    wins = {k: dict.fromkeys(NAMES, 0) for k in ORDERS}
    check(len(d["elapsed_ms"]) == len(blocks(index)), "Missing timing pairs")
    for j, row in enumerate(d["elapsed_ms"]):
        check(set(row) == set(ORDERS), "Missing matched windows")
        for key in ORDERS:
            clocks = row[key]
            check(
                len(clocks) == 2 * len(NAMES)
                and all(ev.finite(x) and 0 < x < 900000 for x in clocks),
                "Bad event time",
            )
            visits = order(index, j, key)
            means = {}
            for name in NAMES:
                p = visits.index(name)
                means[name] = 500 * (clocks[p] + clocks[-p - 1])
                sums[key][name] += means[name]
            for name in NAMES:
                wins[key][name] += int(means[name] < means["q48"])
    return {
        "sum_us": {
            k: {name: t / (SLOTS * STEPS) for name, t in v.items()}
            for k, v in sums.items()
        },
        "wins": wins,
        "reference": d["reference"],
    }


def summary(groups):
    check(
        len(groups) == 40 and len({g["reference"] for g in groups}) == 40,
        "Wrong layer results",
    )
    result = {}
    for layout in ORDERS:
        times = [g["sum_us"][layout] for g in groups]
        totals = {n: sum(row[n] for row in times) for n in NAMES}
        result[layout] = {
            n: {
                "sum_us": totals[n],
                "ratio": totals["q48"] / totals[n],
                "layers": sum(row[n] < row["q48"] for row in times),
                "blocks": sum(g["wins"][layout][n] for g in groups),
            }
            for n in NAMES
        }
    return {
        "routes": SHA,
        "positions": 40 * SLOTS * STEPS,
        "blocks": 40 * len(blocks(0)),
        "bf16_per_layout_and_method": 40 * SLOTS * STEPS * 8 * 2048,
        "timings": result,
        "natural_over_permuted": {
            n: result["permuted"][n]["sum_us"] / result["natural"][n]["sum_us"]
            for n in NAMES
        },
    }


def audit(d, raw, before, git):
    read()
    check(
        d["ptx"] == PROFILE.ptx and d["warps"] == PROFILE.warps,
        "Changed layout or geometry",
    )
    changed = {k for k in raw["source"] if raw["source"][k] != d["source"].get(k)}
    check(changed == digits.CHANGED, "Unexpected code changes")
    return reuse.audit(
        d, raw, before, git, profile=PROFILE, compare=measured, reduce=summary
    )


def verify(folder, inputs, git):
    raw, before = reuse.kernel.verify(inputs / "quint-kernel", inputs, git)
    result = audit(ev.read(folder / "measure.json"), raw, before, git)
    check(result == ev.read(folder / "summary.json"), "Changed trace totals")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    print(verify(a.folder, a.inputs, a.git))
