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
WARM_PAIRS = 256
STEADY_REPLAYS = 32
INDEXED = (3, 7, 11, 15, 23, 27, 35, 39)
SHAPES = {
    "shared": (timing.LAYERS, 256),
    "kv": (INDEXED, 128),
    "ranked": (INDEXED, 640),
}


def validate(record, kind, base, *, replays=timing.REPLAYS):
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
            *timing.times(case, replays=replays),
        )


def same_work(data, earlier):
    ev.check(
        data["earlier"] == earlier["verified"] and data["warm_pairs"] == WARM_PAIRS,
        "Wrong warmup or comparison",
    )
    for current, previous in zip(data["groups"], earlier["groups"], strict=True):
        for field in (
            "kind",
            "layers",
            "columns",
            "source",
            "restored",
            "bytes",
            "side",
        ):
            ev.check(current[field] == previous[field], "Changed projection layout")
        for new, old in zip(current["cases"], previous["cases"], strict=True):
            ev.check(
                all(new[k] == old[k] for k in ("width", "input", "control", "routing")),
                "Changed input, route or reference",
            )


def report(data, reference, *, git, earlier=None):
    if earlier is not None:
        report(earlier, reference, git=git)
        same_work(data, earlier)
    else:
        ev.check(
            not {"warm_pairs", "earlier"} & data.keys(), "Missing earlier measurements"
        )
    retrieval_check.provenance(data, reference, SOURCES, git, builds=(ev.HERE,))
    ev.check(
        data["rounds"] == timing.ROUNDS == timing.lanes.ROUNDS
        and timing.REPLAYS == timing.lanes.REPEATS
        and data["replays"]
        == (STEADY_REPLAYS if earlier is not None else timing.REPLAYS)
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
        out.writerows(validate(record, kind, prior["cases"], replays=data["replays"]))
    return text.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", nargs="?", type=Path, default=OUT)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    cli.add_argument(
        "--steady", action="store_true", help="Check the sustained comparison"
    )
    cli.add_argument("--short", type=Path, default=OUT)
    a = cli.parse_args()
    if a.steady and a.folder == OUT:
        a.folder = OUT / "steady"
    summary = report(
        ev.read(a.folder / "gates.json"),
        ev.read(a.records / "reference.json"),
        git=a.git,
        earlier=ev.read(a.short / "gates.json") if a.steady else None,
    )
    path = a.folder / "summary.csv"
    if a.write:
        path.write_text(summary)
    ev.check(summary == path.read_text(), "Regenerate gate summary")
    print(summary, end="")
