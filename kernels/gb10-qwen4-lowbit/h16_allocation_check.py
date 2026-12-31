"""Choose H16 residuals under a byte limit using all experts with equal weight."""

import argparse
import csv
import io
from pathlib import Path

import budgets
import cyclic_check as cyclic
import evidence as ev
import h16_shards_check as shards
import retrieval_check

SOURCES = shards.SOURCES | {
    "h16_allocation_check.py",
    "h16_allocation_run.py",
    "h16_distortion.py",
    "budgets.py",
    "plans.py",
}
OUT = ev.OUT.parent / "h16-allocation"
SHARDS = "a7d145e6951601dfa3c6fed4d150d0e6fe951fb0237668e730e4f241868e0a40"
SCALE = 10**12
# 15/4 bits per parameter, including shared H16 tables.
LIMIT = 15 * budgets.PARAMETERS // 32


def capacity(limit):
    ev.check(type(limit) is int, "Need a byte count")
    feasible = [
        i
        for i in range(121)
        if budgets.parity_storage(3, 0, i)["resident_model_bytes"] <= limit
    ]
    ev.check(feasible, "Budget below W3")
    return max(feasible)


def frontier(costs):
    """Minimize total distortion at each exact cost. Break ties lexicographically.

    States within one layer are (none, down, gate/up, both). The bit mask is
    also its cost in 256 x 512 x 2048 residual units. No additivity between
    projections within the same expert is assumed.
    """
    table = {0: (0, ())}
    for score in costs:
        ev.check(
            len(score) == 4 and all(type(v) is int and v >= 0 for v in score),
            "Invalid layer scores",
        )
        new = {}
        for used, (loss, mask) in table.items():
            for i, delta in enumerate(score):
                prop = (loss + delta, (*mask, i))
                if used + i not in new or prop < new[used + i]:
                    new[used + i] = prop
        table = new
    return table


def spread(n):
    """n midpoint samples among 40 layers."""
    ev.check(type(n) is int and 0 <= n <= 40, "Invalid allocation")
    return {(2 * j + 1) * 40 // (2 * n) for j in range(n)}


def uniform(units):
    # Assign a comparable fraction to each side. Round to the nearest
    # feasible gate/up count, reserving the remainder for down.
    ev.check(type(units) is int and 0 <= units <= 120, "Invalid budget")
    up = (units + 1) // 3
    high, low = spread(up), spread(units - 2 * up)
    return tuple(2 * (i in high) + (i in low) for i in range(40))


def matched(mask):
    """Spread the same histogram of projection pairs independently of scores."""
    n = len(mask)
    counts = [mask.count(i) for i in range(4)]
    used = [0] * 4
    order = []
    for k in range(1, n + 1):
        i = max(range(4), key=lambda j: k * counts[j] - n * used[j])
        order.append(i)
        used[i] += 1
    ev.check(used == counts, "Matched schedule changed the counts")
    return tuple(order)


def plans(costs):
    ev.check(len(costs) == 40, "Incomplete layers")
    table = frontier(costs)
    k = capacity(LIMIT)
    mask = table[k][1]
    return {
        "joint": list(mask),
        "even": list(uniform(k)),
        "matched": list(matched(mask)),
    }


def total(costs, mask):
    return sum(item[m] for item, m in zip(costs, mask, strict=True))


def report(costs):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        (
            "units",
            "resident_bytes",
            "bpw",
            "up",
            "down",
            "both",
            "joint_loss",
            "even_loss",
            "matched_loss",
            "joint_mask",
        )
    )
    for k, (loss, mask) in sorted(frontier(costs).items()):
        data = budgets.parity_storage(3, 0, k)
        even, control = uniform(k), matched(mask)
        scores = (loss, total(costs, even), total(costs, control))
        ev.check(
            sum(mask) == sum(even) == sum(control) == k and min(scores) == loss,
            "Allocation or capacity mismatch",
        )
        writer.writerow(
            (
                k,
                data["resident_model_bytes"],
                f"{data['resident_model_bpw']:.9f}",
                mask.count(2) + mask.count(3),
                mask.count(1) + mask.count(3),
                mask.count(3),
                *(f"{s / (10240 * SCALE):.12f}" for s in scores),
                "".join(map(str, mask)),
            )
        )
    return out.getvalue()


def aggregate(row, i, control):
    ev.check(type(row["layer"]) is int and row["layer"] == i, "Changed layer")
    ev.check(row["index"] == cyclic.index(i), "Changed check expert")
    ev.check(len(row["weights"]) == len(row["sample"]) == 2, "Missing projection")
    for digest in row["weights"]:
        ev.sha(digest)
    for p, sample in enumerate(row["sample"]):
        ref = control["rows"][2 * i + p]
        ev.check(
            sample
            == [
                ref["input_sha256"],
                ref["old_vs_cache"]["base"][1],
                ref["shard"]["decoded"],
            ],
            "Mismatched original or reconstruction",
        )
    ev.check(row["prior"] == control["rows"][2 * i]["prior"][1], "Changed gain prior")
    experts = row["experts"]
    ev.check(
        len(experts) == 256
        and all(
            len(item) == 4 and all(type(v) is int and 0 <= v <= 2**62 for v in item)
            for item in experts
        ),
        "Incomplete or invalid per-expert scores",
    )
    return [sum(col) for col in zip(*experts, strict=True)]


def audit(data, control, *, git):
    retrieval_check.provenance(data, control, SOURCES, git, builds=(ev.HERE,))
    ev.check(
        control["verified"]
        == SHARDS
        == ev.fingerprint({k: v for k, v in control.items() if k != "verified"})
        and data["cache"] == control["cache"]
        and data["scale"] == SCALE
        and data["limit"] == LIMIT
        and len(data["rows"]) == 40,
        "Changed checkpoint, units or budget",
    )
    costs = [aggregate(r, i, control) for i, r in enumerate(data["rows"])]
    ev.check(
        ev.fingerprint(data["plans"]) == ev.fingerprint(plans(costs)), "Changed plan"
    )
    return report(costs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--shards", type=Path, default=shards.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    expected = audit(
        ev.read(a.folder / "weights.json"), ev.read(a.shards / "shards.json"), git=a.git
    )
    path = a.folder / "frontier.csv"
    if a.write:
        path.write_text(expected)
    ev.check(path.read_bytes() == expected.encode(), "Stale allocation table")
    print(expected.splitlines()[0])
    for units in (0, capacity(LIMIT), 120):
        print(expected.splitlines()[units + 1])
