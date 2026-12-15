"""Recompute paired MoE times, output coverage and exact storage independently."""

import argparse
import csv
import io
from pathlib import Path
from statistics import median

import evidence as ev
import lane_check as lanes
import retrieval_check

OUT = ev.OUT.parent / "expert-tiles"
SOURCES = lanes.SOURCES | {
    "expert_tiles.py",
    "expert_tiles_check.py",
    "retrieval_check.py",
}
LAYERS = lanes.LAYERS
SHAPES = {"gate_up_proj": (1024, 2048), "down_proj": (2048, 512)}
# (target positions, common experts out of eight).
DECODE = (
    (1, 0),
    (2, 1),
    (3, 2),
    (4, 2),
    (5, 2),
    (6, 3),
    (7, 3),
    (8, 0),
    (8, 4),
    (8, 8),
    (12, 4),
    (16, 7),
)
PREFILL = (1, 4, 16, 32, 64, 81, 129)
ORDER = ("prior", "rust")
ROUNDS = 12
REPLAYS = 4


def plan():
    for width, shared in DECODE:
        yield ("decode", width, shared, width * 8)
    for count in PREFILL:
        # Equal populations below the limit of the private prefill schedule.
        yield ("prefill", count, 0, count * min(256, 16384 // count))


def times(record):
    values = record["runs"]
    ev.check(set(values) == set(ORDER), "Expected both paths")
    for v in values.values():
        ev.check(v["output"] == record["control"], "Different expert output")
        ev.check(
            len(v["ms"]) == ROUNDS and all(ev.finite(t) and t > 0 for t in v["ms"]),
            "Incomplete timings",
        )
    prior, current = (values[key]["ms"] for key in ORDER)
    ratios = [p / c for p, c in zip(prior, current, strict=True)]
    scale = 1000 / (REPLAYS * len(LAYERS))
    return (
        round(median(prior) * scale, 4),
        round(median(current) * scale, 4),
        round(median(ratios), 5),
        round(min(ratios), 5),
        round(max(ratios), 5),
        sum(c < p for p, c in zip(prior, current, strict=True)),
    )


def projection(group):
    name = group["name"]
    m, k = SHAPES[name]
    elements = len(LAYERS) * 256 * m * k
    ev.check(
        len(group["source"]) == len(set(group["source"])) == len(LAYERS),
        "Missing weight matrices",
    )
    for h in group["source"]:
        ev.sha(h)
    ev.check(set(group["layouts"]) == set(ORDER), "Unknown layout")
    for tag, mult, block in (("prior", 49, 128), ("rust", 46, 64)):
        store = group["layouts"][tag]
        side = store["side"]
        ev.check(
            type(side) is int
            and 0 <= side <= elements
            and side % block == 0
            and store["bytes"] == elements * mult // 32 + side
            and store["restored"] == ev.fingerprint(group["source"]),
            "Storage or restored weights changed",
        )
    ev.check(len(group["cases"]) == len(tuple(plan())), "Missing routing case")
    for case, signature in zip(group["cases"], plan(), strict=True):
        ev.check(case["schedule"] == list(signature), "Unexpected routing pattern")
        for field in ("input", "router", "control"):
            ev.sha(case[field])
        amount = signature[-1] * len(LAYERS) * m
        yield [name, *signature, amount, *times(case)]


def report(doc, reference, git):
    retrieval_check.provenance(doc, reference, SOURCES, git, builds=(ev.HERE,))
    ev.check(
        doc["layers"] == list(LAYERS)
        and doc["rounds"] == ROUNDS
        and doc["replays"] == REPLAYS
        and [p["name"] for p in doc["groups"]] == list(SHAPES),
        "Changed schedule",
    )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "projection",
            "phase",
            "positions_or_rows_per_expert",
            "shared",
            "assignments",
            "elements",
            "prior_us",
            "rust_us",
            "paired_median",
            "paired_min",
            "paired_max",
            "wins",
        ]
    )
    for group in doc["groups"]:
        writer.writerows(projection(group))
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--records", type=Path, default=ev.OUT)
    args = p.parse_args()
    table = report(
        ev.read(args.folder / "times.json"),
        ev.read(args.records / "reference.json"),
        args.git,
    )
    path = args.folder / "summary.csv"
    if args.write:
        path.write_text(table)
    ev.check(path.read_text() == table, "Stale expert times")
    print(table, end="")
