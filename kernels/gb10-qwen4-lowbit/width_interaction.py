"""Audit the interaction of two projection widths, without any calibration set.

Only the four weight-derived distortions enter the optimizer. Executed model
quality is joined afterwards, never inferred for an unmeasured allocation.
"""

import argparse
import json
from pathlib import Path

import budget_paths
import evidence as ev
import expert_widths as widths


def approximate(row, context):
    """Separate the costs using one fixed peer width or both with equal mass.

    Return nonnegative integers with the same minimizers. A per-expert
    constant disappears in the allocation problem. The last value is the
    range of twice the objective residual over the four choices.
    """
    if len(row) != 4 or any(type(c) is not int or c < 0 for c in row):
        raise ValueError("Expected four nonnegative integer distortions")
    a, b, c, d = row
    cross = a + d - b - c
    if context == "w3":
        residual = (0, 0, 0, 2 * cross)
    elif context == "p4":
        residual = (2 * cross, 0, 0, 0)
    elif context == "average":
        residual = (cross, 0, 0, cross)
    else:
        raise ValueError("Unknown conditioning")
    scores = [2 * cost - err for cost, err in zip(row, residual, strict=True)]
    return [v - min(scores) for v in scores], max(residual) - min(residual)


def changes(a, b):
    diff = [i ^ j for i, j in zip(a, b, strict=True)]
    return {
        "experts": sum(v != 0 for v in diff),
        "up": sum(bool(v & 2) for v in diff),
        "down": sum(v & 1 for v in diff),
        "both": diff.count(3),
    }


def allocation(rows, capacity, optimal, context):
    proxy, bound = zip(*(approximate(r, context) for r in rows), strict=True)
    pick, dual = widths.solve(proxy, capacity)
    pairs = list(zip(rows, optimal, pick, proxy, strict=True))
    gap = sum(r[j] - r[i] for r, i, j, _ in pairs)
    saving = sum(v[i] - v[j] for _, i, j, v in pairs)
    upper = sum(bound) - saving
    ev.check(
        all(sum(widths.COST[j] for j in m) <= capacity for m in (pick, optimal))
        and 0 <= 2 * gap <= upper
        and saving >= 0
        and dual["objective"] == sum(v[j] for _, _, j, v in pairs),
        "Invalid minimizer or residual bound",
    )
    return pick, {
        "changed": changes(optimal, pick),
        "loss_increase": gap,
        "twice_bound": upper,
        "proxy_gain": saving,
        "mask_sha256": ev.fingerprint(pick),
        "used_kib": dual["used_kib"],
    }


def risk(values, mask):
    """Sum the largest 1, 8 or 256 relative errors separately in each layer."""
    if len(values) != 40 * 256 or not all(
        type(m) is int and m in range(4) for m in mask
    ):
        raise ValueError("Expected 40 layers and four choices")
    costs = [r[m] for r, m in zip(values, mask, strict=True)]
    layers = [
        sorted(costs[i : i + 256], reverse=True) for i in range(0, len(costs), 256)
    ]
    return {str(k): sum(sum(layer[:k]) for layer in layers) for k in (1, 8, 256)}


def sensitivity(w, plans):
    rows = [r for block in w["rows"] for r in block["scores"]]
    cross = [a + d - b - c for a, b, c, d in rows]
    result = {
        "source": widths.SOURCE,
        "positive": sum(x > 0 for x in cross),
        "negative": sum(x < 0 for x in cross),
        "abs_sum": sum(map(abs, cross)),
        "scale": widths.layer.SCALE,
        "plans": {},
    }
    for profile, limit in widths.LIMITS.items():
        ref = plans["plans"][profile]
        mask = ref["mask"]
        objective = sum(v[j] for v, j in zip(rows, mask, strict=True))
        ev.check(objective == ref["stats"]["objective"] > 0, "Missing joint control")
        stats = {}
        for context in ("w3", "p4", "average"):
            pick, record = allocation(
                rows, (limit - widths.RESERVE) // widths.UNIT, mask, context
            )
            info = widths.details(pick, rows)
            ev.check(
                info["resident_bytes"] <= limit
                and info["objective"] == objective + record["loss_increase"],
                "Wrong byte limit or objective",
            )
            stats[context] = {**record, "resident_bytes": info["resident_bytes"]}
        result["plans"][profile] = {
            "limit": limit,
            "objective": objective,
            "variants": stats,
        }
    deployed = {p: d["mask"] for p, d in plans["plans"].items()}
    for p, data in w["plans"].items():
        deployed[p] = [m for m in data["mask"] for _ in range(256)]
    result["executed"] = {
        p: {"sums": risk(rows, m), "bytes": widths.details(m, rows)["resident_bytes"]}
        for p, m in sorted(deployed.items())
    }
    return result


def audit(inputs, git):
    plans = widths.checked(inputs, git)
    ev.check(
        ev.read(inputs / "expert-widths/plan.json") == plans,
        "Different original allocations",
    )
    result = sensitivity(ev.read(inputs / "channel4/weights.json"), plans)
    # Join measured quality only for published layouts.
    panel = {e["profile"]: e for e in budget_paths.collect(inputs)}
    for profile, record in result["executed"].items():
        v = panel[profile]
        ev.check(record["bytes"] == v["model_bytes"], "Different checkpoint size")
        record.update(correct=v["correct"], ppl=v["ppl"], same_ids=v["same_ids"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = audit(args.inputs, args.git)
    record = args.inputs / "expert-widths" / "interaction.json"
    expected = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.write:
        record.write_text(expected)
    ev.check(expected.encode() == record.read_bytes(), "Changed sensitivity audit")
    for profile, d in result["plans"].items():
        print(profile, {k: r["changed"]["experts"] for k, r in d["variants"].items()})


if __name__ == "__main__":
    main()
