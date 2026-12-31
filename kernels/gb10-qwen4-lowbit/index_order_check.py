"""Offline provenance and counterexample checks for the 32K score reduction."""

import argparse
import hashlib
import math
from itertools import combinations
from pathlib import Path

import evidence as ev
import qsa_check
import retrieval_check
import summarize

OUT = ev.OUT.parent / "selector" / "index-order.json"
SOURCES = qsa_check.SOURCES | {"index_order_run.py", "index_order_check.py"}
GROUPS = (1024, 2048, 4096, 8192)
WIDTHS = (*range(1, 9), 16)
TRIPLES = math.comb(128, 3)


def halves():
    # Sum columns 0..63 and 64..127 in order, then add the two totals.
    # With a singleton on the left, it must join the other two last.
    chosen = bytes(0 if i < 64 <= j else 2 for i, j, _ in combinations(range(128), 3))
    return hashlib.sha256(chosen).hexdigest()


def trees():
    ordered = qsa_check.expectation()["sha256"]
    previous = halves()
    return [
        {
            "capacity": 4 * n,
            "queries": d,
            "prior": previous if (n, d) == (8192, 4) else ordered,
            "fixed": ordered,
        }
        for n in GROUPS
        for d in range(1, 5)
    ]


def lengths():
    return [
        {
            "width": w,
            "lengths": w // 2,
            "fp32": 4 * sum(range(w // 2 + 1, w + 1)),
            "incorrect_lengths": 0,
            "mismatches": 0,
        }
        for w in GROUPS
    ]


def example(proof):
    ev.sha(proof["native"])
    for label, count, bit, value in (
        ("prior", 32, 0.0, 0.0),
        ("fixed", 0, 2.0**-25, 2.0**-9),
    ):
        result = proof[label]
        ev.sha(result["digest"])
        ev.check(
            result["dot"] == [bit] * 4
            and result["values"] == [value] * 4
            and result["mask_errors"] == count
            and result["bf16_errors"] == count * 512
            and (result["digest"] == proof["native"]) == (label == "fixed"),
            "Incorrect or missing top-512 regression",
        )


def compare(entries):
    ev.check([item["width"] for item in entries] == list(GROUPS), "Missing capacity")
    for block in entries:
        n = block["width"]
        ev.check([r["d"] for r in block["rows"]] == list(WIDTHS), "Missing queries")
        for row in block["rows"]:
            ev.sha(row["reference"])
            changed = n == 8192 and row["d"] >= 4
            ev.check(
                row["fp32"] == row["d"] * 4 * n
                and row["new"] == 0
                and type(row["old"]) is int
                and 0 <= row["old"] <= row["fp32"]
                and (row["old"] > 0) == changed
                and row["actual"] == row["reference"],
                "Unexpected FP32 dots",
            )


def verify(data, base, *, git):
    retrieval_check.provenance(
        data, base, SOURCES, git, builds=(ev.HERE, summarize.ATTN)
    )
    ev.check(
        len({m["kernel"]["commit"] for m in data["build"].values()}) == 1,
        "Changed source revision",
    )
    ev.check(data["trees"] == trees(), "Unexpected cancellation order")
    ev.check(data["lengths"] == lengths(), "Missing or changed live prefix")
    example(data["example"])
    compare(data["random"])
    print(
        f"{TRIPLES} triples, {sum(d['lengths'] for d in lengths())} group counts, "
        f"{sum(d['fp32'] for d in lengths())} unpadded FP32 scores, "
        "32 membership changes and 16384 BF16 differences corrected"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    verify(ev.read(a.output), ev.read(a.records / "reference.json"), git=a.git)
