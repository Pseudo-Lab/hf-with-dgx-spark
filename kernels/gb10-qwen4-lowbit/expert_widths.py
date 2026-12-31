"""Exact multiple-choice knapsack on the frozen, calibration-free Qwen4 scores.

The budget reserves a W3 dictionary and a 256-entry signed lookup for
*every* projection. Savings from homogeneous projections are reported
after selecting the widths, never spent a second time.
"""

import argparse
import json
from fractions import Fraction
from itertools import groupby
from pathlib import Path

import blend_plan as layer
import budgets
import evidence as ev
import footprint

SOURCE = "4b9982157f04aa1a436a0e2f3d64170d092b3e5aba0f27dc0ef06d192f4970f2"
OUT = ev.OUT.parent / "expert-widths"
UNIT = 1024
BOOK = 4096
MAP = 256 * 4
# 00=W3/W3, 01=W3/P4, 10=P4/W3, 11=P4/P4 for gate+up/down.
COST = (0, 111, 220, 331)
FIXED = layer.NON_EXPERT + layer.PERSISTENT
RESERVE = layer.footprint([0] * 40)["resident_bytes"] + 80 * MAP + layer.TABLES
LIMITS = {
    "expert4": 27_743_878_904,
    "expert35": FIXED + budgets.EXPERTS * 7 // 16,
}


def _relax(values, capacity):
    """Sorted lower envelopes, taking only whole segments up to the first cut."""
    segments = []
    for i, x in enumerate(values):
        start = 0
        while start < 3:
            slope, end = max(
                (Fraction(x[start] - x[j], COST[j] - COST[start]), j)
                for j in range(start + 1, 4)
            )
            if slope <= 0:
                break
            segments.append((-slope, i, start, end))
            start = end
    base = [0] * len(values)
    left = capacity
    for price, i, start, end in sorted(segments):
        inc = COST[end] - COST[start]
        if inc > left:
            return base, left, -price
        ev.check(base[i] == start, "Non-convex envelope")
        base[i] = end
        left -= inc
    return base, left, Fraction(0)


def _competitive(items, bound):
    """Eliminate exchanges that cannot occur in an improving optimum.

    For the same signed cost, any strictly cheaper exchange at a different
    expert must already have a changed expert. Otherwise swap the changes
    for strictly smaller distortion. Count only that expert's minimum
    penalty. Each expert has at most one exchange for a given signed cost.
    Equal penalties do not dominate one another.
    """
    by_cost = {}
    for minimum, i, changes in items:
        for r, w, j in changes:
            by_cost.setdefault(w, []).append((r, i, j, minimum))
    keep = set()
    for group in by_cost.values():
        spent = 0
        for r, tied in groupby(sorted(group), key=lambda entry: entry[0]):
            if r + spent >= bound:
                break
            for _, i, j, minimum in tied:
                keep.add((i, j))
                spent += minimum
    return keep


def solve(values, capacity, *, warm=200):
    """Return an exact integer minimizer for the reserved budget, plus a dual bound.

    At cut price a/b the base minimizes b*loss+a*cost. For a changed
    expert let r be its change in that quantity. For feasible solutions
    b times the gap to the relaxed optimum is sum(r) + a*unused. Both
    terms are nonnegative. Dynamic programming uses signed cost changes,
    so exchanging a large allocation for several smaller ones is allowed.
    """
    if (
        type(capacity) is not int
        or capacity < 0
        or type(warm) is not int
        or warm < 0
        or not values
        or any(
            len(x) != 4 or any(type(y) is not int or y < 0 for y in x) for x in values
        )
    ):
        raise ValueError(
            "Need four nonnegative integer scores and a nonnegative KiB budget"
        )
    base, left, price = _relax(values, capacity)
    a, b = price.numerator, price.denominator
    initial = sum(x[m] for x, m in zip(values, base, strict=True))
    bound = b * initial - left * a
    best = (left * a, ())
    items = []
    for i, (x, m) in enumerate(zip(values, base, strict=True)):
        changes = []
        for j, w in enumerate(COST):
            if j == m:
                continue
            r = (x[j] - x[m]) * b + (w - COST[m]) * a
            ev.check(r >= 0, "Invalid reduced cost")
            if r < best[0]:
                changes.append((r, w - COST[m], j))
        if changes:
            items.append((min(changes)[0], i, changes))

    # An initial subset improves the incumbent used for pruning. It is
    # never used as a cutoff on the number of items or DP states.
    dp = {0: (0, ())}
    keep = None
    for n, (low, i, changes) in enumerate(sorted(items)):
        if low >= best[0]:
            break
        if n == warm:
            keep = _competitive(items, best[0])
        if keep is not None:
            changes = [entry for entry in changes if (i, entry[2]) in keep]
            if not changes:
                continue
        new = dp.copy()
        for w, (r, edits) in dp.items():
            if r + low >= best[0]:
                continue
            for y, inc, j in changes:
                used = w + inc
                if r + y >= best[0] or (used in new and new[used][0] <= r + y):
                    continue
                path = (*edits, (i, j))
                new[used] = r + y, path
                if used <= left:
                    best = min(best, (r + y + (left - used) * a, path))
        dp = new

    for i, j in best[1]:
        base[i] = j
    used = sum(COST[j] for j in base)
    final = sum(x[j] for x, j in zip(values, base, strict=True))
    ev.check(
        used <= capacity and b * final == bound + best[0],
        "Inconsistent dual certificate",
    )
    return base, {
        "capacity_kib": capacity,
        "used_kib": used,
        "price": [a, b],
        "initial": initial,
        "slack_kib": left,
        "edits": len(best[1]),
        "lower_numerator": bound,
        "gap_numerator": best[0],
        "denominator": b,
        "objective": final,
    }


def choices(mask):
    if (
        type(mask) not in (tuple, list)
        or len(mask) != 10240
        or any(type(j) is not int or j not in range(4) for j in mask)
    ):
        raise ValueError("Use the four masks for all 40 x 256 experts")
    return [
        [3 + ((j >> bit) & 1) for j in mask[i : i + 256]]
        for i in range(0, len(mask), 256)
        for bit in (1, 0)
    ]


def details(mask, values):
    """Independent sizes using the matrix shapes, packed fields and live tables."""
    widths = choices(mask)
    counts = [row.count(4) for row in widths]
    sizes = []
    for side, count in enumerate(counts):
        values_per_expert = (2 - side % 2) * 2048 * 512
        columns = (2048, 512)[side % 2]
        w3 = values_per_expert * 3 // 8 + values_per_expert // 64 + 2 * columns
        p4 = values_per_expert // 2
        sizes.append(
            w3 * (256 - count)
            + p4 * count
            + BOOK * (count < 256)
            + MAP * (0 < count < 256)
        )
    model_bytes = FIXED + sum(sizes)
    tables = layer.TABLES if any(counts) else 0
    resident = model_bytes + tables
    scores = [x[j] for j, x in zip(mask, values, strict=True)]
    return {
        "mask_sha256": ev.fingerprint(mask),
        "pairs": [mask.count(i) for i in range(4)],
        "p4_counts": counts,
        "mixed": sum(0 < c < 256 for c in counts),
        "matrix_bytes": sizes,
        "tables": tables,
        "model_bytes": model_bytes,
        "resident_bytes": resident,
        "expert_bpw": 8 * (resident - FIXED) / budgets.EXPERTS,
        "model_bpw": 8 * resident / budgets.PARAMETERS,
        **footprint.aligned(resident),
        "objective": sum(scores),
        "mean": sum(scores) / (len(mask) * layer.SCALE),
        "worst": max(scores) / layer.SCALE,
    }


def plans(w):
    ev.check(
        w["verified"]
        == SOURCE
        == ev.fingerprint({k: v for k, v in w.items() if k != "verified"})
        and w["plans"]["channel4"]["resident_bytes"] == LIMITS["expert4"],
        "Changed input weights",
    )
    rows = [row["scores"] for row in w["rows"]]
    scores = [x for row in rows for x in row]
    sums = [[sum(x) for x in zip(*row, strict=True)] for row in rows]
    result = {}
    for name, limit in LIMITS.items():
        mask, dual = solve(scores, (limit - RESERVE) // UNIT)
        data = details(mask, scores)
        reserved = RESERVE + dual["used_kib"] * UNIT
        comparison = layer.select(sums, limit)
        baseline = details([j for j in comparison for _ in range(256)], scores)
        ev.check(
            data["resident_bytes"] <= reserved <= limit
            and baseline["resident_bytes"]
            == layer.footprint(comparison)["resident_bytes"]
            <= limit
            and data["objective"] == dual["objective"],
            "Budget mismatch",
        )
        result[name] = {
            "mask": mask,
            "limit": limit,
            "reserved": reserved,
            "dual": dual,
            "stats": data,
            "layer_mask": comparison,
            "layer": baseline,
        }
    reference = details(
        [j for j in w["plans"]["channel4"]["mask"] for _ in range(256)], scores
    )
    return {"weights": SOURCE, "channel4": reference, "plans": result}


def checked(inputs, git):
    import blend_check

    w = ev.read(inputs / "channel4/weights.json")
    refs = blend_check.references(inputs, git)
    blend_check.weights(w, refs, git=git)
    return plans(w)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--output", type=Path, default=OUT / "plan.json")
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = checked(args.inputs, args.git)
    expected = json.dumps(data, sort_keys=True, allow_nan=False) + "\n"
    if args.write:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(expected)
    ev.check(args.output.read_bytes() == expected.encode(), "Changed expert assignment")
    for name, v in data["plans"].items():
        r = v["stats"]
        print(
            name,
            r["mask_sha256"],
            r["model_bpw"],
            r["expert_bpw"],
            r["mean"],
            r["worst"],
        )


if __name__ == "__main__":
    main()
