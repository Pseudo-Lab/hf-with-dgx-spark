"""Validate device-resident prefill plans against original and paired traces."""

import argparse
from pathlib import Path

import evidence as ev
import prefill_latency_check as prior
import retrieval_check

PREVIOUS = "031405c858383f04b8ed43c09e3c47cc8d1c60c7"
METHODS = ("original", "guarded", "device")
SOURCES = prior.SOURCES | {"device_jobs_run.py", "device_jobs_check.py"}


def builds(data):
    current = data["build"][ev.HERE.name]
    old = data["previous"]
    ev.check(
        old["kernel"]["commit"] == PREVIOUS
        and old["kernel"]["dirty"] is False
        and old["kernel-builder"] == current["kernel-builder"]
        and current["kernel"]["commit"] != PREVIOUS,
        "Unexpected sync control or builder",
    )


def check_launch(log, n):
    # Upper bounds, not necessarily the active counts of any one layer.
    size = 8 * n
    limits = [
        min(size, 256),
        min(size // 2, 256),
        min(size // 16, 768),
        min(size // 17, 256),
        size // 40,
        size // 32,
        size,
        8192,
    ]
    ev.check(
        log["limits"] == limits
        and all(
            all(a <= b for a, b in zip(counts, limits, strict=True))
            for counts in log["jobs"]
        ),
        "Insufficient grid",
    )
    ev.check(
        log["barriers"]
        == [
            40 if key != "device" else 1
            for key in prior.order(
                [c[0] for c in prior.CASES].index(log["name"]), METHODS
            )
        ],
        "Unexpected number of host transfers",
    )


def report(doc, ref, model, base, control, git):
    prior.report(model, ref, base, control, git)
    retrieval_check.provenance(doc, base, SOURCES, git, builds=prior.PACKAGES)
    builds(doc)
    ev.check(
        doc["study"] == model["verified"]
        and doc["reference"] == ref["verified"]
        and all(doc[k] == model[k] for k in ("pairs", "experts", "weights")),
        "Different model or prefill references",
    )
    for row, prev, case in zip(doc["rows"], model["rows"], prior.CASES, strict=True):
        ev.check(
            row["name"] == case[0] and row["jobs"] == prev["jobs"], "Changed route"
        )
        check_launch(row, case[2])
    return prior.table(doc, ref, METHODS)


def main(a):
    base = ev.read(a.records / "reference.json")
    control = ev.read(a.records / "lossless-plus.json")
    ev.validate(control, base)
    path = a.folder / "device-jobs.csv"
    text = report(
        ev.read(a.folder / "device-jobs.json"),
        ev.read(a.folder / "reference.json"),
        ev.read(a.folder / "model.json"),
        base,
        control,
        a.git,
    )
    if a.write:
        path.write_text(text)
    else:
        ev.check(path.read_text() == text, "Changed table")
    print(text, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=prior.OUT)
    parser.add_argument("--records", type=Path, default=ev.OUT)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args())
