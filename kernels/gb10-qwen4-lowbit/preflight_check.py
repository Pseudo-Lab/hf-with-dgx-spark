"""Audit standalone GB10 verification over every committed prefix on a CPU."""

import argparse
import csv
import io
from pathlib import Path
from statistics import mean

import evidence as ev
import retrieval_check
import search_check

SOURCES = {
    "accuracy.py",
    "benchmark_model.py",
    "dash_check.py",
    "dash_inputs.py",
    "dash_run.py",
    "evidence.py",
    "experiment.py",
    "preflight_check.py",
    "preflight_run.py",
    "public_original.py",
    "quality.py",
    "record.py",
    "retrieval_check.py",
    "search_check.py",
    "study.py",
    "summarize.py",
    "trace_check.py",
}
OUT = ev.OUT.parent / "preflight"
WIDTHS = (16, 32, 64)
ORDER = ("restart", "extend", "extend", "restart")


def schedule(width, restart):
    if type(width) is not int or width not in WIDTHS or type(restart) is not bool:
        raise ValueError("Expected a wide block and an explicit control")
    return [i for j in range(1, width + 1) for i in range(1 if restart else j, j + 1)]


def prefix_hashes(serial, width):
    ev.check(len(serial) == max(WIDTHS), "Missing serial prefix")
    return [ev.fingerprint(s) for s in serial[:width]]


def validate_rows(data):
    serial = data["serial"]
    size = 0
    for n, row in enumerate(serial, 1):
        ev.check(
            set(row) == {"length", "logits", "cache"}
            and type(row["length"]) is int
            and row["length"] == 19 + n,
            "Unexpected serial prefix",
        )
        ev.sha(row["logits"])
        size += ev.cache_size(row["cache"], row["length"]) * sum(n <= w for w in WIDTHS)
    ev.check(
        data["prefixes"] == {str(w): prefix_hashes(serial, w) for w in WIDTHS},
        "Different prefix states or logits",
    )
    ev.check(len(data["runs"]) == len(ORDER), "Missing control or repeat")
    results = []
    for index, (trial, method) in enumerate(zip(data["runs"], ORDER, strict=True)):
        ev.check(
            trial["mode"] == method and len(trial["blocks"]) == len(WIDTHS),
            "Changed ABBA order",
        )
        for w, block in zip(WIDTHS, trial["blocks"], strict=True):
            steps = schedule(w, method == "restart")
            ev.check(
                type(block["width"]) is int
                and block["width"] == w
                and block["tile"] == (32 if w > 16 else 8)
                and type(block["tile"]) is int
                and type(block["ns"]) is int
                and block["ns"] > 0
                and type(block["steps"]) is int
                and block["steps"] == len(steps)
                and block["schedule"] == ev.fingerprint(steps)
                and block["commits"] == list(range(1, w + 1))
                and all(type(t) is int for t in block["commits"]),
                "Incomplete prefix verification",
            )
            results.append(
                {
                    "index": index,
                    "mode": method,
                    "width": w,
                    "steps": len(steps),
                    "commits": w,
                    "seconds": block["ns"] / 1e9,
                }
            )
    summaries = []
    for width in (*WIDTHS, sum(WIDTHS)):
        group = [r for r in results if r["width"] == width or width == sum(WIDTHS)]
        stats = {"width": width if width in WIDTHS else "all", "commits": width}
        for mode in ("restart", "extend"):
            part = [r for r in group if r["mode"] == mode]
            rows = [
                sum(r["seconds"] for r in part if r["index"] == i)
                for i, k in enumerate(ORDER)
                if k == mode
            ]
            stats[mode + "_steps"] = sum(row["steps"] for row in part) // 2
            stats[mode + "_first_s"], stats[mode + "_second_s"] = rows
            stats[mode + "_s"] = mean(rows)
        stats["speedup"] = stats["restart_s"] / stats["extend_s"]
        summaries.append(stats)
    return summaries, size


def audit(data, base, *, git):
    retrieval_check.provenance(data, base, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        len({b["kernel"]["commit"] for b in data["build"].values()}) == 1
        and data["mode"] == "tiles"
        and data["draft_bytes"] == 581592576
        and data["traces"] == base["traces"]
        and type(data["startup_ns"]) is int
        and data["startup_ns"] > 0,
        "Unexpected build, control output or configuration",
    )
    return validate_rows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=OUT)
    parser.add_argument("--records", type=Path, default=ev.OUT)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    base = ev.read(args.records / "reference.json")
    ev.validate(base, base)
    rows, size = audit(ev.read(args.out / "trials.json"), base, git=args.git)
    text = io.StringIO()
    csvfile = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    csvfile.writeheader()
    csvfile.writerows(rows)
    dest = args.out / "summary.csv"
    if args.write:
        dest.write_text(text.getvalue())
    ev.check(dest.read_text() == text.getvalue(), "Changed timings")
    print(text.getvalue(), end="")
    print(size, "cache elements", ev.V * sum(WIDTHS), "final-row logits")


if __name__ == "__main__":
    main()
