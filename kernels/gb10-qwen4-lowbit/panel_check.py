"""Audit W4 CUDA Rust screen panels against the full 8-row reference offline."""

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

SOURCES = head.SOURCES | {"panel_run.py", "panel_check.py"}
METHODS = ("interval", "greedy")
WIDTHS = (16, 32)


def times(block, method, width):
    ev.check(set(block) == {"triton", "rust"}, "Missing panel control")
    a, b = block["triton"], block["rust"]
    ev.check(
        len(a) == len(b) == head.ROUNDS
        and all(ev.finite(n) and n > 0 for n in (*a, *b)),
        "Invalid paired CUDA times",
    )
    ratios = [x / y for x, y in zip(a, b, strict=True)]
    return {
        "width": width,
        "method": method,
        "triton_us": median(a),
        "rust_us": median(b),
        "median_ratio": median(ratios),
        "wins": sum(x > 1 for x in ratios),
        "pairs": len(a),
    }


def proof(item, old):
    for name in ("native", "rounding"):
        expected = old[name]
        row = item[name]
        ev.check(
            row["kept"] == expected["kept"]
            and len(row["kept"]) == 256
            and all(head.integer(k, 1, ev.V) for k in row["kept"])
            and row["tied_positions"] == expected["tied_positions"]
            and row["argmax_checks"] == 512
            and row["logits_checked"] == 256 * ev.V
            and row["interval_words"] == 512 * ev.V
            and all(
                type(row[k]) is int
                for k in (
                    "argmax_checks",
                    "logits_checked",
                    "interval_words",
                    "tied_positions",
                )
            ),
            "Different panel coverage, tie count or retained rows",
        )
        for k in ("estimates", "bounds", "shortlist"):
            ev.sha(row[k])


def validate(data, native, prior, *, git):
    head.validate(prior, native, git=git, grouped=True)
    trace_check.environment(data, native)
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"})
        and data["prior"] == prior["verified"]
        and data["native_logits"] == prior["native_logits"]
        and data["samples"] == prior["samples"]
        and data["index"]
        == {k: v for k, v in prior["grouped"].items() if k != "index_ms"}
        and set(data["sources"]) == SOURCES,
        "Changed run, model inputs or W4 parameters",
    )
    for k in ("kernel", "kernel-builder"):
        part = data["build"][k]
        ev.check(
            part["dirty"] is False and re.fullmatch("[0-9a-f]{40}", part["commit"]),
            "Dirty panel build",
        )
    rev = data["build"]["kernel"]["commit"]
    for name, digest in data["sources"].items():
        ev.sha(digest)
        if git:
            path = summarize.SOURCES.get(name, ev.HERE) / name
            ev.check(
                summarize.historical(rev, path) == digest, "Wrong panel source " + name
            )
    rows = []
    first = None
    for d, item in zip(WIDTHS, data["records"], strict=True):
        ev.check(
            type(item["width"]) is int
            and item["width"] == d
            and item["windows"] == 256 // d
            and type(item["windows"]) is int,
            "Wrong panel size or window count",
        )
        proof(item, prior["records"][0]["grouped"])
        sample = [item[k] for k in ("native", "rounding")]
        if first is None:
            first = sample
        ev.check(sample == first, "Width-dependent estimates, bounds or shortlist bits")
        for method in METHODS:
            rows.append(times(item[method], method, d))
    return rows


def main(a):
    rows = validate(
        ev.read(a.out / "panels.json"),
        ev.read(a.records / "reference.json"),
        ev.read(a.prior),
        git=a.git,
    )
    f = io.StringIO()
    w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path = a.out / "panels.csv"
    if a.write:
        path.write_text(f.getvalue())
    ev.check(path.read_text() == f.getvalue(), "Stale panel summary")
    print(f.getvalue(), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=head.DST)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--prior", type=Path, default=head.DST / "grouped.json")
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    main(p.parse_args())
