"""Check QSA prefix-cut experiments and derive a wall-time and memory table."""

import argparse
import csv
import io
import re
from pathlib import Path
from statistics import median

import evidence as ev
import summarize
import trace_check

LENGTHS = (2049, 2177, 3072, 4096, 8065, 16257, 32641)
WIDTHS = (256, 512, 1024, 2048)
METHODS = ("expanded", "shared", "truncated", *(str(w) for w in WIDTHS))
ROUNDS = 7
SOURCES = {
    "tile_bench.py",
    "tile_check.py",
    "accuracy.py",
    "quality.py",
    "benchmark_model.py",
    "experiment.py",
    "record.py",
    "study.py",
    "evidence.py",
    "summarize.py",
    "trace_check.py",
}
OUT = ev.OUT.parent / "prefill"


SCAN_INPUTS = ("q", "k", "keys", "values", "intra", "decay", "state")
PHASE_ROUNDS = 8
PHASES = tuple((op, n) for n in LENGTHS for op in ("index", "scan"))


def phase_sizes(kind, n):
    if kind == "index":
        return {"indices": n * 2051}
    ev.check(kind == "scan", "Unsupported phase")
    return {"out": n * 32 * 128, "state": 32 * 128 * 128}


def phase_rows(doc):
    n, kind = doc["n"], doc["operator"]
    ev.check((kind, n) in PHASES, "Unexpected assignment")
    sizes = phase_sizes(kind, n)
    levels = {"indices": 4, "out": 2, "state": 4}
    size = sum(levels[k] * v for k, v in sizes.items())
    expected = {"scores", "positions"} if kind == "index" else set(SCAN_INPUTS)
    ev.check(set(doc["inputs"]) == expected, "Missing prefill operand")
    for x in doc["inputs"].values():
        ev.sha(x)
    runs = doc["runs"]
    ev.check(set(runs) == {"prior", "fused"}, "Unpaired method")
    answers = runs["prior"]["outputs"]
    ev.check(set(answers) == set(sizes), "Missing answer")
    for x in answers.values():
        ev.sha(x)
    for data in runs.values():
        ev.check(data["outputs"] == answers, "Different output bits")
        ev.check(
            type(data["extra_bytes"]) is int and data["extra_bytes"] >= size,
            "Bad incremental allocation",
        )
        ev.check(
            len(data["ms"]) == PHASE_ROUNDS
            and all(ev.finite(v) and v > 0 for v in data["ms"]),
            "Bad phase timing",
        )
    old, new = (runs[k] for k in ("prior", "fused"))
    rate = [x / y for x, y in zip(old["ms"], new["ms"], strict=True)]
    return [
        n,
        kind,
        sum(sizes.values()),
        *(round(median(v["ms"]), 5) for v in (old, new)),
        round(median(rate), 5),
        round(min(rate), 5),
        round(max(rate), 5),
        sum(x > 1 for x in rate),
        *(round(v["extra_bytes"] / 2**20, 3) for v in (old, new)),
    ]


def phase_table(data):
    trials = data["phases"]
    ev.check(
        [(row["operator"], row["n"]) for row in trials] == list(PHASES),
        "Incomplete prefill pairs",
    )
    stream = io.StringIO()
    write = csv.writer(stream, lineterminator="\n")
    write.writerow(
        [
            "length",
            "operator",
            "elements",
            "prior_ms",
            "fused_ms",
            "median_ratio",
            "min_ratio",
            "max_ratio",
            "wins",
            "prior_mib",
            "fused_mib",
        ]
    )
    for row in trials:
        write.writerow(phase_rows(row))
    return stream.getvalue()


def ratios(item):
    """Compare exactly one execution of each backend per round and input."""
    n = item["n"]
    size = n * 16 * 256
    ev.check(item["shape"] == [1, n, 16, 256], "Changed shape")
    ev.check(set(item["inputs"]) == {"q", "k", "v", "selected"}, "Missing input")
    for val in item["inputs"].values():
        ev.sha(val)
    paths = item["measurements"]
    ev.check(set(paths) == set(METHODS), "Incomplete method set")
    serial = paths["expanded"]
    ev.sha(serial["digest"])
    results = []
    for key in METHODS:
        row = paths[key]
        ev.sha(row["digest"])
        diff = row["changed"]
        ev.check(
            type(diff) is int
            and 0 <= diff <= size
            and (not diff) == (row["digest"] == serial["digest"]),
            "Inconsistent output fingerprint",
        )
        if key != "truncated":
            ev.check(diff == 0, "Changed BF16 output")
        ev.check(
            type(row["extra_bytes"]) is int and row["extra_bytes"] >= 2 * size,
            "Invalid peak allocation",
        )
        ms = row["ms"]
        ev.check(
            len(ms) == ROUNDS and all(ev.finite(t) and t > 0 for t in ms),
            "Invalid timing",
        )
        scale = [a / b for a, b in zip(serial["ms"], ms, strict=True)]
        results.append(
            [
                n,
                key,
                size,
                diff,
                round(median(ms), 5),
                round(median(scale), 5),
                round(min(scale), 5),
                round(max(scale), 5),
                round(row["extra_bytes"] / 2**20, 3),
            ]
        )
    return results


def audit(data, reference, git):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Changed experiment",
    )
    trace_check.environment(data, reference)
    ev.check(set(data["sources"]) == SOURCES, "Incomplete sources")
    for field in ("kernel", "kernel-builder"):
        entry = data["build"][field]
        ev.check(
            entry["dirty"] is False and re.fullmatch("[0-9a-f]{40}", entry["commit"]),
            "Dirty build",
        )
    rev = data["build"]["kernel"]["commit"]
    for f, d in data["sources"].items():
        ev.sha(d)
        if git:
            ev.check(
                summarize.historical(rev, summarize.SOURCES.get(f, ev.HERE) / f) == d,
                "Changed source " + f,
            )
    ev.check([r["n"] for r in data["tests"]] == list(LENGTHS), "Missing test length")
    buf = io.StringIO()
    rows = csv.writer(buf, lineterminator="\n")
    rows.writerow(
        [
            "length",
            "method",
            "elements",
            "bitwise_different",
            "median_ms",
            "paired_median",
            "paired_min",
            "paired_max",
            "extra_mib",
        ]
    )
    for trial in data["tests"]:
        rows.writerows(ratios(trial))
    phase_table(data)
    return buf.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=OUT)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    opt = cli.parse_args()
    doc = ev.read(opt.folder / "tiles.json")
    table = audit(
        doc,
        ev.read(opt.records / "reference.json"),
        opt.git,
    )
    dest = opt.folder / "summary.csv"
    if opt.write:
        dest.write_text(table)
    ev.check(dest.read_bytes() == table.encode(), "Stale QSA prefill table")
    print(table, end="")
    phases = phase_table(doc)
    dest = opt.folder / "phases.csv"
    if opt.write:
        dest.write_text(phases)
    ev.check(dest.read_bytes() == phases.encode(), "Stale phase table")
    print(phases, end="")
