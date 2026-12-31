"""Recompute mixed expert layout selection from every GB10 graph interval."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "reports/qwen4-gb10/gb10-01/mixed-layout"
RAW = "2b083e4bea35da77c8fe9bd101c4c0155888139f0b7d3b9a4a5fe21219270df3"
LAYER = {"expert4": 39, "expert35": 31}
SIZES = ((1, 1), (2, 1), (2, 2), (4, 1), (4, 2), (6, 1), (8, 1), (8, 4), (8, 8))
SINGLE = {
    f"h{plane}0{factor}w{n}"
    for plane in (0, 1)
    for factor in ("11", "12", "14", "22")
    for n in (1, 2, 4, 8)
}
SPLIT = {
    x + y + "w" + z
    for x in ("h0111", "h1111")
    for y in ("h0211", "h0212", "h0214")
    for z in ("24", "44", "48", "88")
}
BASE = {f"base{i}" for i in (1, 2, 4, 8)}
ALL = SINGLE | SPLIT | BASE | {"prod"}


def check(value, msg):
    if not value:
        raise ValueError(msg)


def records(rows):
    n = 0
    cases = {}
    for profile, end in LAYER.items():
        for layer in (5, 22, end):
            for part, width in (("up", 1024), ("down", 2048)):
                for slots, share in SIZES:
                    key = f"{profile}-{layer}-{part}-{slots}-{share}"
                    item = rows[key]
                    batch = max(5, 128 // (8 * ((slots + share - 1) // share)))
                    check(
                        item["count"] == batch
                        and item["elements"] == batch * 8 * slots * width
                        and re.fullmatch("[0-9a-f]{64}", item["digest"]),
                        "Wrong comparison size",
                    )
                    clocks = item["times"]
                    check(
                        set(clocks) == set(item["med"]) == ALL,
                        "Missing layout or clock",
                    )
                    for name, samples in clocks.items():
                        check(
                            len(samples) == 8
                            and all(
                                type(x) in (float, int) and math.isfinite(x) and x > 0
                                for x in samples
                            )
                            and median(samples) == item["med"][name],
                            "Bad interval or median",
                        )
                    cases[profile, layer, part, slots, share] = item["med"]
                    n += item["elements"] * 2 * len(ALL)
    check(
        len(rows) == len(cases) == 108 and len(ALL) == 61, "Unexpected projection scan"
    )
    return cases, n


def elapsed(cases, key):
    return math.fsum(t[key] for t in cases)


def score(cases, key):
    # The sum of the medians is a replay of the fixed set, not a workload model.
    stock = elapsed(cases, "prod")
    candidate = elapsed(cases, key)
    return {
        "stock_us": stock,
        "candidate_us": candidate,
        "rate_ratio": stock / candidate,
        "wins": sum(t[key] < t["prod"] for t in cases),
        "cases": len(cases),
    }


def select(cases):
    result = {}
    for side in ("up", "down"):
        train = [
            t for (_, l, d, _, _), t in cases.items() if d == side and l in (5, 22)
        ]
        test = {
            p: [
                t
                for (k, l, d, _, _), t in cases.items()
                if k == p and d == side and l == layer
            ]
            for p, layer in LAYER.items()
        }
        held = [sample for values in test.values() for sample in values]
        check(len(train) == 36 and len(held) == 18, "Coverage")
        for tag, keys in (
            ("grid", BASE),
            ("single", SINGLE),
            ("split", SPLIT),
            ("overall", ALL),
        ):
            pick = min(keys, key=lambda k: (elapsed(train, k), k))
            result[side + "_" + tag] = {
                "pick": pick,
                "selection": score(train, pick),
                "evaluation": score(held, pick),
                **{p: score(t, pick) for p, t in test.items()},
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=OUT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = (args.folder / "study.json").read_bytes()
    if args.folder.resolve() == OUT.resolve():
        check(hashlib.sha256(data).hexdigest() == RAW, "Changed original timings")
    cases, words = records(json.loads(data))
    stats = select(cases)
    result = {"cases": len(cases), "elements": words, "comparisons": stats}
    raw = json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n"
    output = args.folder / "summary.json"
    if args.write:
        output.write_text(raw)
    check(output.read_text() == raw, "Different selection")
    print(words, "BF16 elements checked for direct and captured launches")
    for k, choice in stats.items():
        print(
            k,
            choice["pick"],
            choice["evaluation"]["wins"],
            choice["evaluation"]["rate_ratio"],
        )


if __name__ == "__main__":
    main()
