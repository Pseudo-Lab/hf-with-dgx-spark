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


def profiles(private, key, combined):
    if combined:
        name, mode = key.split("-", 1)
        return private / name, mode
    return private, key


def offsets(records, private, *, combined=False):
    result = {}
    for kind, stats in records.items():
        group = {
            mode: raw(*profiles(private, mode, combined), kind, value)
            for mode, value in stats.items()
        }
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
        ev.check(len(stats) >= 2, "Need at least two sequences")
        for a, b, c in combinations(stats, 3):
            for triple in zip(
                table[a + "_" + b], table[a + "_" + c], table[b + "_" + c], strict=True
            ):
                first, second, _ = sorted(i or float("inf") for i in triple)
                ev.check(first == second, "Inconsistent common prefix")
    return result


def changes(answers, positions):
    """Keep count of changed decisions by the location of the first changed token."""
    rows = []
    for a, b in combinations(answers, 2):
        buckets = {name: [] for name in ("same", "first", "2-64", "65+", "all")}
        for i, left, right in zip(
            positions[a + "_" + b], answers[a], answers[b], strict=True
        ):
            ev.check(
                left["ids_sha256"] == right["ids_sha256"]
                and (left["output_sha256"] == right["output_sha256"]) == (i == 0)
                and (i != 0 or left["correct"] == right["correct"]),
                "Mispaired decisions",
            )
            key = (
                "same"
                if i == 0
                else "first"
                if i == 1
                else "2-64"
                if i <= 64
                else "65+"
            )
            buckets[key].append((left, right))
            buckets["all"].append((left, right))
        for key, subset in buckets.items():
            ref = [x for x, _ in subset]
            alt = [y for _, y in subset]
            data = ev.transitions(ref, alt)
            rows.append(
                {
                    "left": a,
                    "right": b,
                    "split": key,
                    "questions": len(subset),
                    "left_correct": sum(x["correct"] for x in ref),
                    "right_correct": data["correct"],
                    "wrong_to_correct": data["wrong_to_correct"],
                    "correct_to_wrong": data["correct_to_wrong"],
                    "same_grade": len(subset)
                    - data["wrong_to_correct"]
                    - data["correct_to_wrong"],
                    "paired_p_all": data["mcnemar_p"] if key == "all" else None,
                }
            )
    return rows


def check_pairs(folder, signatures, positions, engine, modes):
    prior = ev.read(folder / "splits.json")
    ev.check(
        prior["runs"] == {m: signatures[engine + "-" + m] for m in modes},
        "Different local runs",
    )
    ev.check(
        prior["verified"]
        == ev.fingerprint({"runs": prior["runs"], "positions": prior["positions"]}),
        "Bad local fingerprint",
    )
    for kind, values in positions.items():
        expected = {
            a + "_" + b: values[engine + "-" + a + "_" + engine + "-" + b]
            for a, b in combinations(modes, 2)
        }
        ev.check(prior["positions"][kind] == expected, "Changed within-engine splits")


def report(a):
    records = {"public": {}, "holdout": {}}
    signatures = {}
    grades = {}
    if a.bloomery or a.combined:
        import bloomery_check as arm
    else:
        arm = qw
    if a.folder is None:
        a.folder = a.panel / arm.OUT.name
    prefix = "nvfp4-" if a.combined else ""
    sources = (
        [("qwengine", qw, a.panel / "qwengine"), ("bloomery", arm, a.folder)]
        if a.combined
        else [("", arm, a.folder)]
    )
    for engine, module, folder in sources:
        for mode in module.MODES:
            key = engine + "-" + mode if engine else mode
            d = ev.read(folder / (mode + ".json"))
            module.audit(d, mode, a.panel, git=a.git)
            if a.combined:
                files = d["setup"]["files"]
                target = files["target"] if engine == "qwengine" else files
                ev.check(
                    d["setup"]["target"] == engines.VTARGET
                    and all(target[k] == v for k, v in qw.FILES["target"].items()),
                    "Mismatched targets",
                )
            records["public"][key] = d["public"]
            records["holdout"][key] = d["clocks"]
            signatures[key] = d["verified"]
            grades[key] = d["answers"]["results"]
    target = a.folder / (prefix + "splits.json")
    if a.private:
        measured = offsets(records, a.private, combined=a.combined)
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
    dst = a.folder / (prefix + "splits.csv")
    if a.write:
        dst.write_bytes(table)
    ev.check(dst.read_bytes() == table, "Stale split summary")
    if a.combined:
        for engine, module, folder in sources:
            check_pairs(folder, signatures, positions, engine, module.MODES)
        body = sparkles_check.table(changes(grades, positions["holdout"])).encode()
        dst = a.folder / "nvfp4-changes.csv"
        if a.write:
            dst.write_bytes(body)
        ev.check(dst.read_bytes() == body, "Stale decision summary")
    print("Verified first differing tokens on both panels for", ", ".join(signatures))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--panel", type=Path, default=ev.OUT.parent)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--bloomery", action="store_true")
    group.add_argument(
        "--combined",
        action="store_true",
        help="Check both NVFP4 engines and five modes. Set --private to their common parent.",
    )
    p.add_argument("--private", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    report(p.parse_args())
