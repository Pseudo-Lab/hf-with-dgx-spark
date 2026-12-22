"""Validate grouped prefill against the original same-activation controls."""

import argparse
import csv
import io
from pathlib import Path

import evidence as ev
import expert_tiles_check as base
import retrieval_check

PREVIOUS = "5ac37f9d2c4fbae960ccabd6505822e774950077"
OUT = ev.OUT.parent / "prefill-tiles"
INITIAL = ev.OUT.parent / "paired-tiles"
SOURCES = base.SOURCES | {"prefill_tiles.py", "prefill_tiles_check.py"}
EXTRA = (17, 33, 65, 80, 96, 257)


def plan():
    for i, spec in enumerate(base.plan()):
        if spec[0] == "prefill":
            yield i, spec
    for i, n in enumerate(EXTRA, len(list(base.plan()))):
        yield i, ("prefill", n, 0, n * min(256, 16384 // n))


def builds(doc):
    old = doc["previous"]
    current = doc["build"][ev.HERE.name]
    ev.check(
        old["kernel"]["commit"] == PREVIOUS
        and old["kernel"]["dirty"] is False
        and old["kernel-builder"] == current["kernel-builder"]
        and current["kernel"]["commit"] != PREVIOUS,
        "Wrong reference package",
    )


def report(doc, reference, initial, git):
    retrieval_check.provenance(doc, reference, SOURCES, git, builds=(ev.HERE,))
    builds(doc)
    controls = ev.read(initial / "times.json")
    ev.check(
        controls["paired_experts"] is True
        and controls["build"][ev.HERE.name] == doc["previous"],
        "Mismatched reference study",
    )
    base.report(controls, reference, git)
    ev.check(
        doc["layers"] == list(base.LAYERS)
        and doc["rounds"] == base.ROUNDS
        and doc["replays"] == base.PAIRED_REPLAYS
        and doc["warmups"] == base.WARMUPS,
        "Changed timing protocol",
    )
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "projection",
            "rows_per_expert",
            "assignments",
            "elements",
            "single_us",
            "tuned_us",
            "single_over_tuned",
            "single_min",
            "single_max",
            "wins_vs_single",
            "earlier_us",
            "earlier_over_tuned",
            "earlier_min",
            "earlier_max",
            "wins_vs_earlier",
        ]
    )
    for group, prior in zip(doc["groups"], controls["groups"], strict=True):
        name = group["name"]
        m, _ = base.SHAPES[name]
        ev.check(
            name == prior["name"]
            and group["source"] == prior["source"]
            and group["layouts"]
            == {**prior["layouts"], "earlier": prior["layouts"]["rust"]},
            "Different source weights or packed footprint",
        )
        for case, (i, spec) in zip(group["cases"], plan(), strict=True):
            ev.check(case["schedule"] == list(spec), "Unexpected assignment")
            for key in ("input", "router", "control"):
                ev.sha(case[key])
                if i < len(prior["cases"]):
                    ev.check(
                        case[key] == prior["cases"][i][key],
                        "Changed activation, route or reference",
                    )
            timing = base.times(case, base.TRIPLE, replays=base.PAIRED_REPLAYS)
            w.writerow(
                [name, spec[1], spec[-1], spec[-1] * m * len(base.LAYERS), *timing]
            )
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--initial", type=Path, default=INITIAL)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = ev.read(a.folder / "times.json")
    table = report(data, ev.read(a.records / "reference.json"), a.initial, a.git)
    path = a.folder / "summary.csv"
    if a.write:
        path.write_text(table)
    ev.check(path.read_text() == table, "Stale prefill timings")
    print(table, end="")
