"""Audit the GB10 index-dot crossover measurements without Torch or CUDA."""

import argparse
import csv
import io
from itertools import permutations
from pathlib import Path
from statistics import median

import evidence as ev
import index_order_check as order
import retrieval_check
import summarize

SOURCES = order.SOURCES | {"index_speed_check.py", "index_speed_run.py"}
ARMS = ("split", "bmm", "rust")
ORDERS = tuple(permutations(ARMS)) * 3
CAPTURE = 12
REPLAY = 4
OUT = order.OUT.parent


def cases():
    for w in order.GROUPS:
        for d in order.WIDTHS:
            yield w, d


def trial(row, w, d):
    times = row["times_us"]
    ev.check(
        row["groups"] == w
        and row["queries"] == d
        and row["fp32"] == w * d * 4
        and row["calls"] == CAPTURE
        and times.keys() == set(ARMS)
        and row["hashes"].keys() == {*ARMS, "single"},
        "Wrong workload or missing Rust launches",
    )
    for key in ("q", "keys"):
        ev.sha(row[key])
    ev.sha(row["hashes"]["single"])
    ev.check(len(set(row["hashes"].values())) == 1, "Changed FP32 dots")
    for samples in times.values():
        ev.check(
            len(samples) == len(ORDERS)
            and all(ev.finite(t) and t > 0 for t in samples),
            "Invalid graph time",
        )
    data = {"capacity": 4 * w, "queries": d, "fp32": row["fp32"]}
    for name in ARMS:
        data[name + "_us"] = median(times[name])
    for name in ARMS[:2]:
        ratios = [a / b for a, b in zip(times[name], times["rust"], strict=True)]
        data[name + "_ratio"] = median(ratios)
        data[name + "_min"] = min(ratios)
        data[name + "_max"] = max(ratios)
        data[name + "_wins"] = sum(z > 1 for z in ratios)
    return data


def verify(data, base, proof, *, git):
    order.verify(proof, base, git=git)
    retrieval_check.provenance(
        data, base, SOURCES, git, builds=(ev.HERE, summarize.ATTN)
    )
    ev.check(
        data["build"] == proof["build"]
        and data["proof"] == proof["verified"]
        and data["orders"] == [list(x) for x in ORDERS]
        and data["capture"] == CAPTURE
        and data["replay"] == REPLAY
        and len(data["rows"]) == len(tuple(cases())),
        "Different order, build or graph",
    )
    rows = [trial(r, w, d) for r, (w, d) in zip(data["rows"], cases(), strict=True)]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    report = verify(
        ev.read(a.folder / "index-speed.json"),
        ev.read(a.records / "reference.json"),
        ev.read(a.folder / "index-rust.json"),
        git=a.git,
    )
    path = a.folder / "index-speed.csv"
    if a.write:
        path.write_text(report)
    ev.check(path.read_bytes() == report.encode(), "Stale graph table")
    print(report, end="")
