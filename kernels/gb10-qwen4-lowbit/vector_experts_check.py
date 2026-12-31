"""Audit the eight-layer paired vector experiment without PyTorch or CUDA."""

import argparse
import csv
import io
import math
from pathlib import Path
from statistics import median

import evidence as ev
import expert_tiles_check as tiles
import prefill_latency_check as prior
import retrieval_check

OUT = ev.OUT.parent / "vector-experts"
SOURCES = (
    prior.SOURCES
    | tiles.SOURCES
    | {
        "vector_experts.py",
        "vector_experts_check.py",
        "lane_bench.py",
    }
)
LAYERS = (2, 7, 11, 14, 18, 24, 33, 39)
METHODS = ("scalar", "vector")
WIDTH = 8
WARMUPS = 6
ROUNDS = 12


def order(idx, d):
    return [
        list(METHODS[:: 1 if (i + idx + d) % 2 == 0 else -1]) for i in range(ROUNDS)
    ]


def replays(d):
    return 8 if d else 1


def timing(row, idx, d):
    runs = row["runs"]
    ev.sha(row["reference"])
    ev.check(
        runs.keys() == set(METHODS)
        and row["order"] == order(idx, d)
        and row["replays"] == replays(d),
        "Wrong ordering or repetitions",
    )
    times = []
    for key in METHODS:
        run = runs[key]
        v = run["ms"]
        ev.check(run["output"] == row["reference"], "Changed projection output")
        ev.check(
            len(v) == ROUNDS
            and all(type(x) is float and math.isfinite(x) and x > 0 for x in v),
            "Invalid elapsed time",
        )
        times.append(v)
    ratios = [a / b for a, b in zip(*times, strict=True)]
    return [
        *(round(median(v) * 1000 / (replays(d) * len(LAYERS)), 5) for v in times),
        round(median(ratios), 6),
        round(min(ratios), 6),
        round(max(ratios), 6),
        sum(x > 1 for x in ratios),
    ]


def proof(data, ref, model):
    ev.check(
        data["reference"] == ref["verified"]
        and data["model_trace"] == model["verified"]
        and data["layers"] == list(LAYERS)
        and data["warmups"] == WARMUPS
        and all(data[k] == model[k] for k in ("weights", "pairs", "experts")),
        "Changed target or protocol",
    )
    ev.check(
        data["proof"]
        == [
            {
                "name": r["name"],
                "trace": ev.fingerprint(r["trace"]),
                "screened": ev.fingerprint(
                    [r["trace"]["output_sha256"], r["trace"]["state"]]
                ),
            }
            for r in ref["rows"]
        ],
        "Wrong target logits, IDs or cache",
    )


def layouts(group, data, side, m, k):
    values = group["formats"]
    ev.sha(group["weights"])
    ev.check(
        values.keys() == set(METHODS) and values["scalar"] == values["vector"],
        "Different storage",
    )
    meta = values["scalar"]
    lower = len(LAYERS) * 256 * m * k * 45 // 32
    extra = [data["pairs"][2 * i + side] for i in LAYERS]
    delta = meta["bytes"] - lower - 64 * sum((c + 7) // 8 for c in extra)
    ev.check(
        meta["restored"] == group["weights"]
        and meta["overflow"] == extra
        and 0 <= delta <= len(LAYERS) * 256 * m * k
        and delta % 64 == 0,
        "Bad weight payload",
    )


def report(data, ref, model, base, control, git):
    prior.report(model, ref, base, control, git)
    retrieval_check.provenance(data, base, SOURCES, git, builds=prior.PACKAGES)
    proof(data, ref, model)
    out = io.StringIO()
    write = csv.writer(out, lineterminator="\n").writerow
    write(
        [
            "projection",
            "prompt",
            "width",
            "positions",
            "unique_experts",
            "elements",
            "scalar_us",
            "vector_us",
            "median_ratio",
            "min_ratio",
            "max_ratio",
            "wins",
        ]
    )
    routes = {}
    for side, (group, (key, (m, k))) in enumerate(
        zip(data["groups"], tiles.SHAPES.items(), strict=True)
    ):
        ev.check(group["name"] == key, "Wrong projection")
        layouts(group, data, side, m, k)
        rows = group["rows"]
        ev.check(
            len(rows) == len(prior.CASES) * (WIDTH + 1), "Missing input or projection"
        )
        for j, row in enumerate(rows):
            idx, d = divmod(j, WIDTH + 1)
            name, _, n, _ = prior.CASES[idx]
            total = d or n
            ev.check(
                row["name"] == name
                and row["width"] == d
                and row["elements"] == len(LAYERS) * m * 8 * total,
                "Wrong shape",
            )
            for field in ("input", "routes"):
                ev.sha(row[field])
            unique = row["assignments"]
            ev.check(
                len(unique) == len(LAYERS)
                and all(
                    type(x) is int and 8 <= x <= min(256, 8 * total) for x in unique
                ),
                "Invalid assignment counts",
            )
            if d > 1:
                ev.check(
                    all(
                        0 <= x - y <= 8
                        for x, y in zip(unique, rows[j - 1]["assignments"], strict=True)
                    ),
                    "Not a decode prefix",
                )
            ev.check(
                row["jobs"]
                == ([] if d else [model["rows"][idx]["jobs"][i] for i in LAYERS]),
                "Different prefill schedule",
            )
            item = row["routes"], unique
            if not side:
                routes[(idx, d)] = item
            else:
                ev.check(routes[(idx, d)] == item, "Different experts in the same MLP")
            write(
                [
                    key,
                    name,
                    d,
                    total,
                    sum(unique),
                    row["elements"],
                    *timing(row, idx, d),
                ]
            )
    return out.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, default=OUT, nargs="?")
    cli.add_argument("--traces", type=Path, default=prior.OUT)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--git", action="store_true")
    args = cli.parse_args()
    original = ev.read(args.records / "reference.json")
    control = ev.read(args.records / "lossless-plus.json")
    ev.validate(control, original)
    table = report(
        ev.read(args.folder / "vectors.json"),
        ev.read(args.traces / "reference.json"),
        ev.read(args.traces / "model.json"),
        original,
        control,
        args.git,
    )
    path = args.folder / "summary.csv"
    if args.write:
        path.write_text(table)
    ev.check(path.read_text() == table, "Stale vector timings")
    print(len(table.splitlines()) - 1, "paired projections")
