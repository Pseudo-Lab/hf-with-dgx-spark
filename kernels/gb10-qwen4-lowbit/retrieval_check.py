"""Offline checks of binary search accuracy, size, graph timings and provenance."""

import argparse
import csv
import io
import re
from pathlib import Path
from statistics import median

import evidence as ev
import head_check
import summarize
import trace_check

RUST = ev.HERE.parent / "gb10-binary-draft"
ORACLE = RUST / "tests" / "oracle.py"
BUILDS = (ev.HERE, RUST)
SOURCES = head_check.SOURCES | {"retrieval_check.py", "retrieval_bench.py", ORACLE.name}
SIZE = (16, 64, 128, 512)
GROUP = (256, 128)
WIDTHS = tuple(range(1, 8))
METHODS = ("bf16", "w2", "w1g256", "w1g128")


def source(name):
    if name == "group_qsa.py":
        return ev.HERE / "torch-ext" / "gb10_qwen4_lowbit" / name
    if name == ORACLE.name:
        return ORACLE
    return summarize.SOURCES.get(name, ev.HERE) / name


def provenance(data, reference, sources, git, *, builds=BUILDS):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Changed measurement",
    )
    trace_check.environment(data, reference)
    ev.check(data["sources"].keys() == sources, "Missing source")
    ev.check(set(data["build"]) == {p.name for p in builds}, "Missing kernel")
    for meta in data["build"].values():
        for k in ("kernel", "kernel-builder"):
            ev.check(
                meta[k]["dirty"] is False
                and re.fullmatch("[0-9a-f]{40}", meta[k]["commit"]),
                "Uncommitted build",
            )
    for name, digest in data["sources"].items():
        ev.sha(digest)
        if git:
            rev = data["build"][ev.HERE.name]["kernel"]["commit"]
            ev.check(
                summarize.historical(rev, source(name)) == digest,
                "Changed source " + name,
            )


def validate(data, reference, *, git):
    provenance(data, reference, SOURCES, git)
    ev.sha(data["inputs"])
    ev.check(
        data["logits"]
        == [reference["traces"][k]["raw_sha256"] for k in ("short", "code")],
        "Wrong control logits",
    )
    sizes = {
        "bf16": 2048 * 2 * ev.V,
        "w2": (2048 // 4 + 2048 // 256 * 2) * ev.V,
        **{f"w1g{g}": (2048 // 8 + 2048 // g * 4) * ev.V for g in GROUP},
    }
    ev.check(data["sizes"] == sizes, "Wrong search storage")
    ev.check(
        data["oracles"].keys() == {"w1g128", "w1g256"}, "Missing unfolded reference"
    )
    cases = data["samples"]
    ev.check([r["width"] for r in cases] == list(WIDTHS), "Missing projection widths")
    for sample in cases:
        ev.check(
            set(sample["us"]) == set(METHODS) == set(sample["scores"]),
            "Missing competitor",
        )
        for k, times in sample["us"].items():
            ev.check(
                len(times) == head_check.ROUNDS
                and all(ev.finite(t) and t > 0 for t in times),
                "Invalid event times",
            )
            z = sample["scores"][k]
            ev.sha(z["sha256"])
            if k in data["oracles"]:
                ev.check(z["sha256"] == data["oracles"][k], "W1 output changed")
            q = z["quality"]
            ev.check(
                set(q) == {"same_first", *map(str, SIZE)}
                and all(head_check.integer(v, 0, 256) for v in q.values()),
                "Invalid shortlist recall",
            )
            if sample["width"] == 1 and k == "bf16":
                ev.check(q["same_first"] == 256, "Native projection changed")
    return cases


def table(cases):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        [
            "width",
            "method",
            "median_us",
            "relative_to_w2",
            "faster_than_w2",
            "same_first",
            *[f"hit_at_{i}" for i in SIZE],
        ]
    )
    for case in cases:
        ref = case["us"]["w2"]
        for k in METHODS:
            t = case["us"][k]
            q = case["scores"][k]["quality"]
            w.writerow(
                [
                    case["width"],
                    k,
                    round(median(t), 4),
                    round(median(ref) / median(t), 5),
                    sum(a > b for a, b in zip(ref, t, strict=True)),
                    q["same_first"],
                    *[q[str(i)] for i in SIZE],
                ]
            )
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=head_check.DST)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    text = table(
        validate(
            ev.read(args.folder / "retrieval.json"),
            ev.read(args.records / "reference.json"),
            git=args.git,
        )
    )
    file = args.folder / "retrieval.csv"
    if args.write:
        file.write_text(text)
    ev.check(text == file.read_text(), "Stale retrieval table")
    print(text, end="")
