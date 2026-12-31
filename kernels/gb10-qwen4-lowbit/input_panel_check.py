"""Recompute 40 paired input projection results on CPU from the GB10 records."""

import argparse
import csv
import io
import re
from pathlib import Path
from statistics import median

import evidence as ev
import head_check as head
import summarize
import trace_check

SOURCES = head.SOURCES | {"input_panel_run.py", "input_panel_check.py"}
SEED = 42722
ROWS = 128
NAMES = ("single", "two", "one")


def verify_layer(row, index):
    query = index % 4 == 3
    channels = [8192] if query else [8192, 4096]
    ev.check(
        type(row["layer"]) is int
        and row["layer"] == index
        and row["kind"] == ("query" if query else "joint")
        and row["channels"] == channels
        and all(type(k) is int for k in row["channels"])
        and len(row["weights"]) == len(channels)
        and row["rows"] == ROWS
        and type(row["rows"]) is int
        and len(row["digests"]) == len(NAMES)
        and set(row["digests"]) == set(NAMES)
        and row["digests"]["one"] == row["digests"]["two"] == row["digests"]["single"]
        and len(row["digests"]["single"]) == len(channels),
        "Different layer, shape or single-row output bits",
    )
    for digest in [row["inputs"], *row["weights"], *row["digests"]["single"]]:
        ev.sha(digest)
    runs = row["us"]
    ev.check(
        set(runs) == {"two", "one"}
        and all(
            len(v) == head.ROUNDS and all(ev.finite(t) and t > 0 for t in v)
            for v in runs.values()
        ),
        "Invalid projection event pairs",
    )
    old, new = runs["two"], runs["one"]
    ratios = [x / y for x, y in zip(old, new, strict=True)]
    return {
        "layer": index,
        "kind": row["kind"],
        "values": ROWS * sum(channels),
        "two_us": median(old),
        "one_us": median(new),
        "median_ratio": median(ratios),
        "wins": sum(v > 1 for v in ratios),
        "pairs": len(old),
    }


def validate(data, native, *, git):
    trace_check.environment(data, native)
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"})
        and set(data["sources"]) == SOURCES
        and data["input_seed"] == SEED
        and type(data["input_seed"]) is int,
        "Different run, seed or sources",
    )
    for k in ("kernel", "kernel-builder"):
        part = data["build"][k]
        ev.check(
            part["dirty"] is False and re.fullmatch("[0-9a-f]{40}", part["commit"]),
            "Dirty panel source",
        )
    rev = data["build"]["kernel"]["commit"]
    for name, digest in data["sources"].items():
        ev.sha(digest)
        if git:
            ev.check(
                summarize.historical(rev, summarize.SOURCES.get(name, ev.HERE) / name)
                == digest,
                "Wrong input panel source " + name,
            )
    rows = [
        verify_layer(row, i) for i, row in zip(range(40), data["layers"], strict=True)
    ]
    ev.check(len({x["inputs"] for x in data["layers"]}) == 40, "Layer inputs repeated")
    return rows


def main(a):
    rows = validate(
        ev.read(a.out / "inputs.json"), ev.read(a.records / "reference.json"), git=a.git
    )
    f = io.StringIO()
    writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = a.out / "inputs.csv"
    if a.write:
        path.write_text(f.getvalue())
    ev.check(path.read_text() == f.getvalue(), "Stale input panel summary")
    for group in ("joint", "query", "all"):
        items = [r for r in rows if group in ("all", r["kind"])]
        a0 = sum(r["two_us"] for r in items)
        b0 = sum(r["one_us"] for r in items)
        print(
            group,
            len(items),
            sum(r["median_ratio"] > 1 for r in items),
            a0,
            b0,
            a0 / b0,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, nargs="?", default=ev.OUT.parent / "batch128")
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    main(cli.parse_args())
