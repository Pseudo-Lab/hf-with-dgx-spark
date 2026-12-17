"""Recompute first differing positions without publishing generated tokens."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import median

import engines
import evidence as ev
import qwengine_check as qw
import sparkles_check


def split(left, right):
    if left == right:
        return 0
    return next(
        (
            i
            for i, (a, b) in enumerate(zip(left, right, strict=False), start=1)
            if a != b
        ),
        min(len(left), len(right)) + 1,
    )


def raw(private, mode, kind, stats):
    if kind == "public":
        records = ev.read(private / (mode + "-public.json"))[1:-1]
    else:
        records = ev.read(private / (mode + ".json"))["samples"]
    values = []
    for item, row in zip(records, stats, strict=True):
        ids = item["output"]
        ev.check(
            item["ids_sha256"] == row["ids_sha256"]
            and len(ids) == row["output_tokens"]
            and engines.digest(ids) == row["output_sha256"],
            "Wrong private token record",
        )
        values.append(ids)
    return values


def offsets(records, private):
    result = {}
    for kind, stats in records.items():
        group = {mode: raw(private, mode, kind, value) for mode, value in stats.items()}
        result[kind] = {
            a + "_" + b: [split(x, y) for x, y in zip(group[a], group[b], strict=True)]
            for a, b in combinations(group, 2)
        }
    return result


def audit(records, positions):
    ev.check(records.keys() == positions.keys(), "Missing panel")
    result = []
    for kind, stats in records.items():
        table = positions[kind]
        ev.check(
            set(table) == {a + "_" + b for a, b in combinations(stats, 2)},
            "Missing pair",
        )
        for a, b in combinations(stats, 2):
            indexes = table[a + "_" + b]
            diff = []
            for x, y, i in zip(stats[a], stats[b], indexes, strict=True):
                same = x["output_sha256"] == y["output_sha256"]
                n = x["output_tokens"]
                m = y["output_tokens"]
                ev.check(
                    x["ids_sha256"] == y["ids_sha256"]
                    and type(i) is int
                    and (
                        (same and i == 0 and n == m)
                        or (
                            not same
                            and 1
                            <= i
                            <= min(n, m)
                            + int(n != m and not (x["eos"] if n < m else y["eos"]))
                        )
                    ),
                    "Inconsistent first difference",
                )
                if i:
                    diff.append(i)
            result.append(
                {
                    "panel": kind,
                    "left": a,
                    "right": b,
                    "requests": len(indexes),
                    "same_ids": len(indexes) - len(diff),
                    "changed": len(diff),
                    "first": min(diff) if diff else None,
                    "median": median(diff) if diff else None,
                    "last": max(diff) if diff else None,
                    **{
                        "by_" + str(n): sum(i <= n for i in diff)
                        for n in (32, 64, 128, 256, 512)
                    },
                }
            )
        # If the three sequences first cease to agree at i, at least two
        # of the three pairwise comparisons must also split at i.
        for triple in zip(*table.values(), strict=True):
            first, second, _ = sorted(i or float("inf") for i in triple)
            ev.check(first == second, "Inconsistent common prefix")
    return result


def report(a):
    records = {"public": {}, "holdout": {}}
    signatures = {}
    if a.bloomery:
        import bloomery_check as arm
    else:
        arm = qw
    if a.folder is None:
        a.folder = arm.OUT
    for mode in arm.MODES:
        d = ev.read(a.folder / (mode + ".json"))
        arm.audit(d, mode, a.panel, git=a.git)
        records["public"][mode] = d["public"]
        records["holdout"][mode] = d["clocks"]
        signatures[mode] = d["verified"]
    target = a.folder / "splits.json"
    if a.private:
        measured = offsets(records, a.private)
        if a.write:
            doc = {"runs": signatures, "positions": measured}
            audit(records, measured)
            doc["verified"] = ev.fingerprint(doc)
            target.write_text(
                json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n"
            )
    doc = ev.read(target)
    positions = doc["positions"]
    ev.check(
        doc["runs"] == signatures
        and doc["verified"]
        == ev.fingerprint({"runs": signatures, "positions": positions}),
        "Changed split data",
    )
    if a.private:
        ev.check(measured == positions, "First differing token changed")
    table = sparkles_check.table(audit(records, positions)).encode()
    dst = a.folder / "splits.csv"
    if a.write:
        dst.write_bytes(table)
    ev.check(dst.read_bytes() == table, "Stale split summary")
    print("Verified first differing tokens on both panels for", ", ".join(arm.MODES))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--panel", type=Path, default=ev.OUT.parent)
    p.add_argument("--bloomery", action="store_true")
    p.add_argument("--private", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    report(p.parse_args())
