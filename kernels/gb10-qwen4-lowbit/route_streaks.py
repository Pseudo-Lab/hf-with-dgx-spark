"""How often do eight experts repeat in the actual W3 32-request routing trace?"""

import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import evidence as ev
import route_pressure_check as rt

ROUTES = "0f5d85b5b2d9cff69fa712366382785e9f2628cc566df072a351614e7d887c03"
LENGTHS = (2, 4, 8, 16, 32, 64, 128)


def streaks(seq):
    """Keep both ordered and permutation-invariant runs. Change no slot or layer."""
    ev.check(
        seq and all(len(v) == rt.PER and len(set(v)) == rt.PER for v in seq),
        "Invalid route",
    )
    groups = [frozenset(row) for row in seq]
    overlap = Counter(len(a & b) for a, b in itertools.pairwise(groups))

    def runs(rows):
        return Counter(sum(1 for _ in g) for _, g in itertools.groupby(rows))

    return {"ordered": runs(seq), "set": runs(groups), "overlap": overlap}


def combine(series):
    out = {key: Counter() for key in ("ordered", "set", "overlap")}
    for item in series:
        for k, c in out.items():
            c.update(item[k])
    return out


def summary(total, streams):
    count = streams * rt.STEPS
    links = count - streams
    overlap = total["overlap"]
    ev.check(sum(overlap.values()) == links, "Wrong step boundary")
    row = {
        "steps": count,
        "links": links,
        "overlap": [overlap[k] for k in range(rt.PER + 1)],
        "same_expert_slots": sum(k * n for k, n in overlap.items()),
    }
    for key in ("ordered", "set"):
        runs = total[key]
        ev.check(
            sum(k * v for k, v in runs.items()) == count, "Incomplete run coverage"
        )
        row[key] = {
            "longest": max(runs),
            "histogram": {str(k): v for k, v in sorted(runs.items())},
            "thresholds": {
                str(t): {
                    "runs": sum(v for k, v in runs.items() if k >= t),
                    "positions": sum(k * v for k, v in runs.items() if k >= t),
                    "after_history": sum(max(k - t, 0) * v for k, v in runs.items()),
                    "at_threshold": sum(max(k - t + 1, 0) * v for k, v in runs.items()),
                }
                for t in LENGTHS
            },
        }
    ev.check(
        row["set"]["thresholds"]["2"]["at_threshold"] == overlap[rt.PER],
        "Wrong overlap",
    )
    return row


def calculate(root):
    routes = (root / "routes.bin").read_bytes()
    masks = (root / "masks.bin").read_bytes()
    ev.check(
        hashlib.sha256(routes).hexdigest()
        == ROUTES
        == ev.read(root / "summary.json")["sha256"],
        "Unknown W3 trace",
    )
    ev.check(
        len(routes) == rt.STEPS * rt.LAYERS * rt.SLOTS * rt.PER
        and masks == b"\xff" * (rt.STEPS * rt.LAYERS * 4),
        "Inactive lane or truncated trace",
    )
    stride = rt.LAYERS * rt.SLOTS * rt.PER
    layers = []
    for layer in range(rt.LAYERS):
        streams = []
        for slot in range(rt.SLOTS):
            off = (layer * rt.SLOTS + slot) * rt.PER
            seq = [routes[j : j + rt.PER] for j in range(off, len(routes), stride)]
            ev.check(len(seq) == rt.STEPS, "Wrong timeline")
            streams.append(streaks(seq))
        layers.append(combine(streams))
    return {
        "trace": ROUTES,
        "slots": rt.SLOTS,
        "layers": rt.LAYERS,
        "steps_per_stream": rt.STEPS,
        "overall": summary(combine(layers), rt.LAYERS * rt.SLOTS),
        "by_layer": [summary(data, rt.SLOTS) for data in layers],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=rt.OUT)
    p.add_argument(
        "--output", type=Path, default=rt.OUT.with_name("route-streaks.json")
    )
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = calculate(a.source)
    if a.write:
        with a.output.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    ev.check(result == ev.read(a.output), "Changed expert reuse counts")
    print(result["overall"])
