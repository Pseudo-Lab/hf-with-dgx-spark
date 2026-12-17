"""Recompute 81 paired residual mixer results on CPU from the GB10 records."""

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

SOURCES = head.SOURCES | {"mixer_panel_run.py", "mixer_panel_check.py"}
SEED = 42832
ROWS = 128
HASHES = {
    "partials": ("stripes", "rust"),
    "reduced": ("single", "rust"),
    "activated": ("single", "rust"),
    "results": ("single", "stripes", "rust"),
}


def path(i):
    prefix = "model.language_model."
    if i == 80:
        return prefix + "hyper_connection_mixer"
    return (
        prefix
        + f"layers.{i // 2}."
        + ("mlp" if i % 2 else "attn")
        + "_hyper_connection"
    )


def verify_layer(row, index, *, rows=ROWS):
    ev.check(
        type(row["index"]) is int
        and row["index"] == index
        and row["path"] == path(index)
        and len(row["weights"]) == 2
        and type(row["rows"]) is int
        and row["rows"] == rows,
        "Different mixer, shape or position count",
    )
    for digest in [row["inputs"], *row["weights"]]:
        ev.sha(digest)
    for name, keys in HASHES.items():
        values = row[name]
        ev.check(
            set(values) == set(keys) and len(set(values.values())) == 1,
            "Different mixer bits at " + name,
        )
        ev.sha(values["rust"])
    runs = row["us"]
    ev.check(
        set(runs) == {"stripes", "rust"}
        and all(
            len(v) == head.ROUNDS and all(ev.finite(t) and t > 0 for t in v)
            for v in runs.values()
        ),
        "Invalid projection event pairs",
    )
    old, new = runs["stripes"], runs["rust"]
    ratios = [x / y for x, y in zip(old, new, strict=True)]
    return {
        "index": index,
        "path": row["path"],
        "partials": rows * 43 * 256,
        "outputs": rows * 8192,
        "stripes_us": median(old),
        "rust_us": median(new),
        "median_ratio": median(ratios),
        "wins": sum(v > 1 for v in ratios),
        "pairs": len(old),
    }


def original(int8):
    return ev.read(ev.OUT.parent / "batch128" / "mixers.json") if int8 else None


def validate(data, native, *, git, original=None):
    ev.check(
        data.get("format") == ("int8" if original is not None else None),
        "Different mixer format",
    )
    if original is not None:
        validate(original, native, git=git)
        for a, b in zip(original["layers"], data["layers"], strict=True):
            ev.check(
                a["weights"] == b["original"] and a["inputs"] == b["inputs"],
                "Different original projection or inputs",
            )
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
                "Wrong mixer panel source " + name,
            )
    rows = [
        verify_layer(row, i) for i, row in zip(range(81), data["layers"], strict=True)
    ]
    ev.check(len({x["inputs"] for x in data["layers"]}) == 81, "Layer inputs repeated")
    return rows


def main(a):
    rows = validate(
        ev.read(a.out / "mixers.json"),
        ev.read(a.records / "reference.json"),
        git=a.git,
        original=original(a.int8),
    )
    f = io.StringIO()
    writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = a.out / "mixers.csv"
    if a.write:
        path.write_text(f.getvalue())
    ev.check(path.read_text() == f.getvalue(), "Stale mixer panel summary")
    for group in ("attn", "mlp", "all"):
        items = [r for r in rows if group == "all" or group + "_hyper" in r["path"]]
        a0 = sum(r["stripes_us"] for r in items)
        b0 = sum(r["rust_us"] for r in items)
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
    cli.add_argument("--int8", action="store_true")
    args = cli.parse_args()
    if args.int8 and args.out == ev.OUT.parent / "batch128":
        args.out = ev.OUT.parent / "packed-mixer"
    main(args)
