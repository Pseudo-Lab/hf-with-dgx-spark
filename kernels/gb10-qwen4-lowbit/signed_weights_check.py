"""Check the panel counts and budget for signed scales and circular trellises."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path

import budgets
import evidence as ev
import plans
import retrieval_check
import summarize

OUT = ev.OUT.parent / "signed-scales"
SOURCES = {
    "signed_weights.py",
    "signed_weights_check.py",
    "record.py",
    "plans.py",
    "evidence.py",
    "retrieval_check.py",
    "trace_check.py",
    "summarize.py",
    "budgets.py",
    "experiment.py",
}


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def specs(options, *, cyclic=False):
    for i, (a, b) in enumerate(options["bits"]):
        for part, bits, width in (("gate_up", a, 1024 * 2048), ("down", b, 2048 * 512)):
            if bits < 4:
                yield i, part, bits, 256 * width, options["group"]
    if cyclic:
        return
    for i in range(128):
        yield i, "ple", options["ple_bits"], budgets.PLE // 128, 128


def validate_row(row, spec, *, cyclic=False):
    number, kind, bits, n, g = spec
    ev.check(
        (row["index"], row["part"], row["bits"], row["values"], row["group"]) == spec
        and bits in (2, 3)
        and g in (64, 128)
        and all(
            type(row[k]) is int
            for k in (
                "index",
                "bits",
                "values",
                "group",
                "improved",
                "tied",
                "worse",
                "negative",
            )
        )
        and (cyclic or row["worse"] == 0)
        and min(row["tied"], row["improved"], row["worse"]) >= 0
        and row["tied"] + row["improved"] + row["worse"] == n // 128
        and 0
        <= row["negative"]
        <= (n // g if cyclic else row["improved"] * (128 // g)),
        f"Unexpected counts or larger panel error at {kind} {number}",
    )
    key = "cyclic" if cyclic else "signed"
    ev.check(
        all(ev.finite(row[k]) and row[k] >= 0 for k in ("energy", "original", key))
        and (row["worse"] > 0 or row[key] <= row["original"])
        and (row["improved"] > 0 or row[key] >= row["original"])
        and (cyclic or (row["original"] > row[key]) == (row["improved"] > 0)),
        "Invalid weighted squared error",
    )


def report(data, folder, git, private=None):
    control = ev.read(folder / "reference.json")
    retrieval_check.provenance(data, control, SOURCES, git, builds=(ev.HERE,))
    profile = data["candidate"]
    cyclic = profile in plans.CYCLIC
    key = "cyclic" if cyclic else "signed"
    controls = plans.SIGNED | plans.CYCLIC
    ev.check(
        profile in controls and data["prior"] == controls[profile],
        "Wrong comparison",
    )
    old, new = data["prior"], profile
    options, budget = plans.layout(old, folder)
    candidate = (
        dict(options, cyclic=True) if cyclic else dict(options, signed_scales=True)
    )
    for name in (old, new):
        run = ev.read(folder / f"{name}.json")
        ev.validate(run, control)
        summarize.sources(run, git)
        signature = data["cache"][name]
        ev.sha(signature["sha256"])
        ev.check(
            run["profile"] == name
            and run["storage"] == budget
            and run["options"] == (options if name == old else candidate)
            and signature["record"] == run["verified"]
            and signature["bytes"] == run["cache"]["bytes"],
            "Wrong cache, layer allocation or control",
        )
        if name == new:
            ev.check(
                data["build"][ev.HERE.name] == run["build"][ev.HERE.name],
                "Changed encoder build",
            )
        if private is not None:
            path = private / (name + ".safetensors")
            ev.check(signature["sha256"] == checksum(path), "Changed cache content")
    ev.check(
        set(data["cache"]) == {old, new}
        and data["cache"][old]["sha256"] != data["cache"][new]["sha256"]
        and data["cache"][old]["bytes"] == data["cache"][new]["bytes"]
        and type(data["fixed_bytes"]) is int
        and data["fixed_bytes"] > 0,
        "Invalid storage comparison",
    )
    groups = {}
    coded = 0
    for row, spec in zip(data["rows"], specs(options, cyclic=cyclic), strict=True):
        validate_row(row, spec, cyclic=cyclic)
        _, kind, bits, n, g = spec
        coded += n * bits // 8 + 2 * n // g
        groups.setdefault((kind, bits), []).append(row)
    ev.check(
        coded + data["fixed_bytes"] == budget["model_bytes"] + 280,
        "Incomplete fixed data",
    )
    buf = io.StringIO()
    put = csv.writer(buf, lineterminator="\n").writerow
    put(
        [
            "part",
            "bits",
            "values",
            "panels",
            "improved",
            "tied",
            "worse",
            "negative_scales",
            "scales",
            "old_relative_mse",
            key + "_relative_mse",
            "error_reduction_pct",
        ]
    )
    for (kind, bits), rows in sorted(groups.items()):
        n = sum(row["values"] for row in rows)
        energy, a, b = (
            math.fsum(row[k] for row in rows) for k in ("energy", "original", key)
        )
        counts = [
            sum(row[k] for row in rows)
            for k in ("improved", "tied", "worse", "negative")
        ]
        ev.check(
            energy > 0 and min(a, b) > 0 and (cyclic or b <= a) and counts[-1] > 0,
            "Missing signed candidate",
        )
        put(
            [
                kind,
                bits,
                n,
                n // 128,
                *counts,
                sum(row["values"] // row["group"] for row in rows),
                round(a / energy, 10),
                round(b / energy, 10),
                round(100 * (a - b) / a, 5),
            ]
        )
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", choices=plans.SIGNED | plans.CYCLIC)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--private", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    rec = ev.read(a.folder / (a.candidate + ".json"))
    ev.check(rec["candidate"] == a.candidate, "Mislabeled signed-weight record")
    text = report(rec, a.records, a.git, a.private)
    path = a.folder / (a.candidate + ".csv")
    if a.write:
        path.write_text(text)
    ev.check(text == path.read_text(), "Stale signed-scale summary")
    print(text, end="")
