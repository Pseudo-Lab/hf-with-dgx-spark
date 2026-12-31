"""Score whole-model radix allocations using weights alone, with identical budgets."""

import argparse
import hashlib
import math
import re
from pathlib import Path

import budgets
import evidence as ev
import mix23_check as mix
import radix_check as fit
import summarize

ACTIVE = fit.ACTIVE
CHOICES = (*ACTIVE, 128)
SOURCES = (*mix.SOURCES, "radix_score.py", "radix_score_check.py", "radix_check.py")
BUDGET = 3 * budgets.PARAMETERS // 8
BASE = 128


def references(inputs, git):
    base, _, prior = mix.verify(inputs, git=git)
    d = ev.read(inputs / "radix-fit" / "fit.json")
    chosen = fit.verify(d, fit.reference(inputs, git), git)
    ev.check(
        chosen == ev.read(inputs / "radix-fit" / "summary.json"),
        "Changed held-out scores",
    )
    books = {
        str(n): q["trials"][q["winner"]]["levels"]
        for n in ACTIVE
        for q in (d["sets"][str(n)],)
    }
    return base, prior, d, books


def sources():
    return {k: hashlib.sha256((ev.HERE / k).read_bytes()).hexdigest() for k in SOURCES}


def cost(k):
    group, bits = fit.width(k)
    return 20 * bits // group


def model_bytes(choices):
    """Full serialized model with tag packets aligned only at matrix ends."""
    ev.check(len(choices) == 80, "Expected eighty matrices")
    total = 0
    for i, n in enumerate(choices):
        _, m, k = mix.GEOMETRY[i % 2]
        group, bits = fit.width(n)
        count = 256 * m * k // 8
        tags = (count + group - 1) // group
        total += count * 2 + 16 * ((tags * bits + 127) // 128)
    base = mix.storage(0)
    return total + base["tables"] + base["fixed"] + base["ple"]


def allocate(items, *, paired):
    # One unit is one bit per twenty tags in a down projection. The up
    # matrix is twice as large. Every 128-row table stays allocated, even
    # for a narrower dictionary. Rounding at 80 matrix ends costs <1.6 KiB.
    size = model_bytes([84] * 80)
    # Compare in units of 1/160 byte, including bits-to-bytes conversion.
    # One more unit fits above 84, but two do not. Both bounds include
    # the worst case change in padding at matrix ends.
    stride = 2 if paired else 1
    bits = 256 * 2048 * 512 // 8
    extra = (BUDGET - size) * 160 // bits
    ev.check(
        (BUDGET - size - 1600) * 160 >= bits * extra
        and (BUDGET - size + 1600) * 160 < bits * (extra + 1),
        "Recompute the dynamic-programming capacity",
    )
    limit = 3 * 40 * (cost(84) - cost(64)) + extra
    dp = {0: (0.0, ())}
    for first in range(0, 80, stride):
        next_dp = {}
        scale = sum(2 - i % 2 for i in range(first, first + stride))
        for k in CHOICES:
            delta = (cost(k) - cost(64)) * scale
            error = math.fsum(
                items[i][k] * (2 - i % 2) for i in range(first, first + stride)
            )
            for used, (prev, choices) in dp.items():
                size = used + delta
                if size > limit:
                    continue
                item = prev + error, choices + (k,) * stride
                if size not in next_dp or item < next_dp[size]:
                    next_dp[size] = item
        dp = next_dp
    return list(min(dp.values())[1])


def compare(d, refs):
    base, prior, _, _ = refs
    data = []
    for row, ref in zip(d["rows"], base["rows"], strict=True):
        modes = {n: row["candidates"][str(n)] for n in ACTIVE}
        modes[BASE] = ref["candidates"]["cross128"]
        data.append({n: r["loss"] / row["energy"] for n, r in modes.items()})
    cases = {str(k): [k] * 80 for k in CHOICES}
    cases["paired"] = allocate(data, paired=True)
    cases["split"] = allocate(data, paired=False)
    out = {"mix_score": prior["score"], "modes": {}}
    for name, layout in cases.items():
        n = model_bytes(layout)
        score = (
            math.fsum(
                v[val] * (2 - i % 2)
                for i, (v, val) in enumerate(zip(data, layout, strict=True))
            )
            / 120
        )
        out["modes"][name] = {
            "bytes": n,
            "bpw": n * 8 / budgets.PARAMETERS,
            "score": score,
            "gain_vs_mix": 1 - score / prior["score"],
            "layers": layout,
        }
    a, b, c = (out["modes"][k] for k in ("84", "paired", "split"))
    ev.check(
        c["score"] <= b["score"] <= a["score"]
        and max(v["bytes"] for v in (a, b, c)) <= BUDGET,
        "A cheaper feasible solution exists",
    )
    return out


def audit(d, refs, git):
    base, _, prev, books = refs
    ev.check(
        ev.fingerprint({k: v for k, v in d.items() if k != "verified"}) == d["verified"]
        and d["model"] == ev.REVISION
        and re.fullmatch("[0-9a-f]{40}", d["revision"])
        and set(d["source"]) == set(SOURCES)
        and d["anchors"] == [base["verified"], prev["verified"]]
        and d["books"] == ev.fingerprint(books),
        "Different tables or input",
    )
    for k, h in d["source"].items():
        ev.sha(h)
        if git:
            ev.check(
                summarize.historical(d["revision"], ev.HERE / k) == h,
                "Different source",
            )
    seen = set()
    for p, q in zip(d["rows"], base["rows"], strict=True):
        ev.check(
            all(p[k] == q[k] for k in ("input", "side", "layer", "energy"))
            and set(p["candidates"]) == set(map(str, ACTIVE)),
            "Mismatched inputs",
        )
        for row in p["candidates"].values():
            ev.sha(row["words"])
            ev.check(
                type(row["loss"]) is float and 0 < row["loss"] < p["energy"],
                "Invalid score",
            )
            seen.add(row["words"])
    ev.check(len(seen) == 320, "Duplicate canonical streams")
    return compare(d, refs)


def verify(inputs, git):
    refs = references(inputs, git)
    folder = inputs / "radix-score"
    data = ev.read(folder / "fit.json")
    result = audit(data, refs, git)
    ev.check(ev.read(folder / "plan.json") == result, "Incorrect allocation")
    return data, refs[-1], result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    args = p.parse_args()
    _, _, result = verify(args.inputs, args.git)
    for mode, v in result["modes"].items():
        print(mode, v["bytes"], v["score"], v["gain_vs_mix"])
