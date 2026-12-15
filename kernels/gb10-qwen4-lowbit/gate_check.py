"""Validate exact shared/attention projections and per-route comparisons."""

import argparse
import csv
import io
from pathlib import Path

import evidence as ev
import expert_tiles_check as timing
import retrieval_check

OUT = ev.OUT.parent / "gate-tiles"
SOURCES = timing.SOURCES | {"gate_check.py", "gate_tiles.py"}
INDEXED = (3, 7, 11, 15, 23, 27, 35, 39)
SHAPES = {
    "shared": (timing.LAYERS, 256),
    "kv": (INDEXED, 128),
    "ranked": (INDEXED, 640),
}


def validate(record, kind, base):
    layers, tail = SHAPES[kind]
    side = record["side"]
    count = len(layers) * (1024 + tail) * 2048
    ev.sha(record["source"])
    ev.check(
        record["kind"] == kind
        and record["layers"] == list(layers)
        and record["columns"] == 1024 + tail
        and record["source"] == record["restored"]
        and type(side) is int
        and side % 64 == 0
        and 0 <= side <= count
        and record["bytes"] == count * 23 // 16 + side,
        "Mismatched shared or indexed-attention projection weight",
    )
    shared = kind == "shared"
    for case, control, d in zip(
        record["cases"], base, timing.lanes.WIDTHS, strict=True
    ):
        ev.sha(case["control"])
        if shared:
            ev.sha(case["routing"])
        else:
            ev.check(case["routing"] is None, "Unexpected router")
        ev.check(
            case["input"] == control["input"]
            and case["width"] == control["width"] == d
            and all(run["routing"] == case["routing"] for run in case["runs"].values()),
            "Mismatch in projection input or routes",
        )
        rows = d * len(layers)
        yield (
            kind,
            d,
            rows * ((512 if shared else 1024) + tail),
            rows * 8 if shared else 0,
            *timing.times(case),
        )


def report(data, reference, *, git):
    retrieval_check.provenance(data, reference, SOURCES, git, builds=(ev.HERE,))
    ev.check(
        data["rounds"] == timing.ROUNDS == timing.lanes.ROUNDS
        and data["replays"] == timing.REPLAYS == timing.lanes.REPEATS
        and len(INDEXED) == len(timing.LAYERS),
        "Changed timing schedule",
    )
    prior = ev.read(timing.lanes.OUT / "rows.json")["groups"][0]
    ev.check(prior["name"] == "in_proj_qkv", "Different input panel")
    text = io.StringIO()
    out = csv.writer(text, lineterminator="\n")
    out.writerow(
        [
            "kind",
            "positions",
            "bf16_elements",
            "selected_ids",
            "prior_us",
            "rust_us",
            "median",
            "min",
            "max",
            "wins",
        ]
    )
    for record, kind in zip(data["groups"], SHAPES, strict=True):
        out.writerows(validate(record, kind, prior["cases"]))
    return text.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", nargs="?", type=Path, default=OUT)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    a = cli.parse_args()
    summary = report(
        ev.read(a.folder / "gates.json"),
        ev.read(a.records / "reference.json"),
        git=a.git,
    )
    path = a.folder / "summary.csv"
    if a.write:
        path.write_text(summary)
    ev.check(summary == path.read_text(), "Regenerate gate summary")
    print(summary, end="")
