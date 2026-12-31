"""Reconcile fixed-scale cyclic search with the previously published sample."""

import argparse
import csv
import io
import statistics
from pathlib import Path

import cyclic_check as prior
import evidence as ev
import retrieval_check

SOURCES = prior.SOURCES | {"ring_check.py", "ring_bench.py"}
OUT = ev.OUT.parent / "ring"
LAYERS = (0, 19, 39)
REPLAYS = 8
METHODS = ("t1", "t2", "t4", "t8", "rust")
ROTATIONS = [METHODS[k:] + METHODS[:k] for k in range(len(METHODS))]
ORDER = sum(ROTATIONS, ())
ORDER += ORDER[::-1]


def reconcile(rows, old):
    prior.validate(old)
    prior.validate(rows)
    for row, control in zip(rows, old, strict=True):
        ev.check(
            all(
                row[k] == control[k]
                for k in ("input_sha256", "bytes", "weighted_energy", "energy")
            )
            and row["open_sha256"] == control["decoded_sha256"][0]
            and row["decoded_sha256"][0] == control["decoded_sha256"][1]
            and all(
                [row["open_" + k], row[k][0]] == control[k]
                for k in ("sse", "weighted_sse")
            ),
            "Different weights or earlier paths",
        )
        stable = row["stable_sha256"]
        ev.check(
            len(stable) == 2 and len(stable[0]) == 3 and stable[0] == stable[1],
            "Changed scale, column or table",
        )
        for value in stable[0]:
            ev.sha(value)
        n = row["values"] // 128
        a, b = row["weighted_sse"]
        ev.check(
            row["worse"] == 0
            and ((b < a) == (row["better"] > 0))
            and all(type(row[k]) is int for k in ("cyclic_worse", "still_worse"))
            and 0 <= row["still_worse"] <= row["cyclic_worse"] == control["worse"] <= n
            and row["cyclic_worse"] - row["still_worse"] <= row["better"],
            "Regression or impossible panel counts",
        )


def clocks(rows):
    result = []
    for r in rows:
        t = r["timing"]
        if r["layer"] not in LAYERS:
            ev.check(t is None, "Extra timing")
            continue
        ev.sha(t["symbols_sha256"])
        trials = t["times_us"]
        ev.check(
            tuple(name for name, _ in trials) == ORDER
            and all(ev.finite(us) and us > 0 for _, us in trials),
            "Unbalanced timing",
        )
        times = {
            name: statistics.median(us for key, us in trials if key == name)
            for name in METHODS
        }
        other = min(METHODS[:-1], key=times.get)
        result.append(
            {
                "layer": r["layer"],
                "part": r["part"],
                "bits": r["bits"],
                "paths": r["values"] // 32,
                **{key + "_us": v for key, v in times.items()},
                "fastest_triton_warps": int(other[-1]),
                "speedup": times[other] / times["rust"],
            }
        )
    ev.check(len(result) == len(LAYERS) * 4, "Missing layer timings")
    return result


def compare(rows):
    for values in prior.summarize(rows):
        group = [
            x
            for x in rows
            if x["part"] == values["part"] and x["bits"] == values["bits"]
        ]
        for key in ("", "weighted_"):
            values[key + "refined"] = values.pop(key + "cyclic")
            values[key + "cyclic"] = values.pop(key + "open")
        for k in ("cyclic_worse", "still_worse"):
            values[k] = sum(x[k] for x in group)
        yield values


def render(lines):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=lines[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(lines)
    return out.getvalue()


def report(data, folder, git):
    reference = ev.read(folder / "reference.json")
    retrieval_check.provenance(data, reference, SOURCES, git, builds=(ev.HERE,))
    old = ev.read(prior.OUT / "sample.json")
    prior.report(old, folder, git)
    rows = data["rows"]
    reconcile(rows, old["rows"])
    return {
        "sample.csv": render(list(compare(rows))),
        "encode.csv": render(clocks(rows)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for file, contents in report(
        ev.read(args.folder / "sample.json"), args.records, args.git
    ).items():
        path = args.folder / file
        if args.write:
            path.write_text(contents)
        ev.check(path.read_bytes() == contents.encode(), "Stale " + file)
        print(contents, end="")
