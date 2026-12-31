"""Verify and reconstruct same-input kernel comparisons without Torch or CUDA."""

import argparse
import csv
import io
import re
from itertools import permutations
from pathlib import Path
from statistics import median

import evidence as ev
import summarize
import trace_check

DEST = ev.OUT.parent / "prompt"
SOURCES = {
    "accuracy.py",
    "quality.py",
    "benchmark_model.py",
    "experiment.py",
    "record.py",
    "study.py",
    "evidence.py",
    "prompt_bench.py",
    "prompt_check.py",
    "summarize.py",
    "trace_check.py",
}
SLICES = ((8000, 3969), (30000, 8065), (70000, 16257), (124000, 32641))
LAYERS = (("qsa", 0), ("qsa", 9), ("gdn", 0), ("gdn", 29))
METHODS = {"qsa": ("segmented", "rust"), "gdn": ("separate", "fused", "rust")}


def schedule(kind):
    methods = METHODS[kind]
    orders = list(permutations(methods))
    return [t for i in range(6) for t in orders[i % len(orders)]]


def record(row, n, kind, index):
    ev.check((row["operation"], row["occurrence"]) == (kind, index), "Wrong layer")
    mask = kind == "qsa"
    elements = (
        n * 4096 if mask else 32 * ((n + 63) // 64) * (4 * 8192 + 4096 + 1) + 32 * 16384
    )
    ev.check(
        len(row["inputs"]) == (4 if mask else 5)
        and len(row["output"]) == (1 if mask else 7)
        and row["elements"] == elements,
        "Changed comparison extent",
    )
    for digest in row["inputs"] + row["output"]:
        ev.sha(digest)
    methods = METHODS[kind]
    paths = {
        "segmented": [],
        "separate": [],
        "fused": ["equations"],
        "rust": ["attend"] if mask else ["equations", "solve"],
    }
    ev.check([t["mode"] for t in row["checks"]] == list(methods), "Missing warmup")
    shots = row["times"]
    ev.check([t["mode"] for t in shots] == schedule(kind), "Wrong paired order")
    for t in row["checks"] + shots:
        ev.check(t["kernels"] == paths[t["mode"]], "Wrong kernel dispatch")
    for t in shots:
        ev.check(
            ev.finite(t["ms"])
            and t["ms"] > 0
            and type(t["extra_bytes"]) is int
            and t["extra_bytes"] >= elements * (2 if mask else 4),
            "Invalid cost",
        )
    grouped = [[t for t in shots if t["mode"] == k] for k in methods]

    def costs(name):
        v = [round(median(x[name] for x in g), 6) for g in grouped]
        return [v[0], "" if mask else v[1], v[-1]]

    ratios = [a["ms"] / b["ms"] for a, b in zip(grouped[0], grouped[-1], strict=True)]
    return [
        n,
        kind,
        index,
        elements,
        *costs("ms"),
        *costs("extra_bytes"),
        round(median(ratios), 6),
        sum(v > 1 for v in ratios),
    ]


REPLAYS = 8


def timing_order():
    # Two directions in each pair of pairs.
    return (True, False, False, True) * 4


def suffix_rows(data, n, index, layer):
    cap = 1 << (n - 1).bit_length()
    ev.check(
        data["occurrence"] == index
        and data["capacity"] == cap
        and data["operations"] == REPLAYS,
        "Different tail configuration",
    )
    ev.check(
        len(data["hashes"]) == 5 and data["hashes"][1:3] == layer["inputs"][1:3],
        "Different KV for tail",
    )
    for digest in data["hashes"]:
        ev.sha(digest)
    ev.check(
        len(data["selected"]) == 8
        and all(type(x) is int and 0 < x <= 2051 for x in data["selected"])
        and 0 <= data["unsafe"] <= n,
        "Unexpected visible rows",
    )
    for item, d in zip(data["trials"], range(1, 9), strict=True):
        ev.check(item["width"] == d, "Different query count")
        old, new = [], []
        for shot, prior in zip(item["events"], timing_order(), strict=True):
            ev.check(
                shot["prior"] is prior and ev.finite(shot["ms"]) and shot["ms"] > 0,
                "Invalid graph timing",
            )
            (old if prior else new).append(1000 * shot["ms"] / REPLAYS)
        ratios = [x / y for x, y in zip(old, new, strict=True)]
        yield [
            n,
            cap,
            index,
            d,
            sum(data["selected"][-d:]),
            data["unsafe"],
            round(median(old), 6),
            round(median(new), 6),
            round(median(ratios), 6),
            sum(x > 1 for x in ratios),
        ]


def tail_report(data):
    buf = io.StringIO()
    table = csv.writer(buf, lineterminator="\n")
    table.writerow(
        [
            "tokens",
            "capacity",
            "occurrence",
            "queries",
            "selected",
            "unsafe_rows",
            "prior_us",
            "rust_us",
            "paired_ratio",
            "wins_of_8",
        ]
    )
    for entry, (_, n) in zip(data["slices"], SLICES, strict=True):
        for part, index in zip(entry["suffixes"], (0, 9), strict=True):
            layer = entry["layers"][LAYERS.index(("qsa", index))]
            table.writerows(suffix_rows(part, n, index, layer))
    return buf.getvalue()


def validate(data, control, *, git):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Edited measurement",
    )
    trace_check.environment(data, control)
    builds = data["build"]
    ev.check(
        set(builds) == {ev.HERE.name, summarize.ATTN.name, summarize.RMS.name},
        "Missing build",
    )
    revision = builds[ev.HERE.name]["kernel"]["commit"]
    for info in builds.values():
        for key in ("kernel", "kernel-builder"):
            b = info[key]
            ev.check(
                b["dirty"] is False and re.fullmatch("[0-9a-f]{40}", b["commit"]),
                "Invalid build metadata",
            )
        ev.check(info["kernel"]["commit"] == revision, "Mixed builds")
    ev.check(set(data["sources"]) == SOURCES, "Missing source")
    for name, digest in data["sources"].items():
        ev.sha(digest)
        if git:
            p = summarize.SOURCES.get(name, ev.HERE) / name
            ev.check(
                summarize.historical(revision, p) == digest, "Changed source " + name
            )
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "tokens",
            "operation",
            "occurrence",
            "elements",
            "base_ms",
            "fused_ms",
            "rust_ms",
            "base_extra_bytes",
            "fused_extra_bytes",
            "rust_extra_bytes",
            "paired_ratio",
            "wins_of_6",
        ]
    )
    for entry, (offset, n) in zip(data["slices"], SLICES, strict=True):
        ev.check(entry["offset"] == offset and entry["length"] == n, "Unexpected input")
        for tag in ("prompt", "first_logits"):
            ev.sha(entry[tag])
        for layer, (kind, index) in zip(entry["layers"], LAYERS, strict=True):
            writer.writerow(record(layer, n, kind, index))
    tail_report(data)
    return out.getvalue()


def verify(path, records, git, write):
    doc = ev.read(path / "prompt.json")
    rows = validate(doc, ev.read(records / "lossless-plus.json"), git=git)
    dst = path / "summary.csv"
    if write:
        dst.write_text(rows)
    ev.check(dst.read_text() == rows, "Stale prefill results")
    tails = tail_report(doc)
    traces = path / "suffix.csv"
    if write:
        traces.write_text(tails)
    ev.check(traces.read_text() == tails, "Stale decode results")
    print(rows + tails, end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", nargs="?", type=Path, default=DEST)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    a = cli.parse_args()
    verify(a.path, a.records, a.git, a.write)
