"""Recompute comparisons from complete tensor digests, counts and raw GPU events."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

import flash_plan as p

check = p.require


def integer(x, lo=0, hi=2**63 - 1):
    check(type(x) is int and lo <= x <= hi, "Bad count")
    return x


def error(x, limit):
    check(
        type(x) in (int, float) and math.isfinite(x) and 0 <= x < limit,
        "Error outside limits",
    )
    return x


def hashes(values, n):
    check(type(values) is list and len(values) == n, "Wrong number of fingerprints")
    check(
        all(type(k) is str and re.fullmatch("[0-9a-f]{64}", k) for k in values),
        "Malformed digest",
    )


def changed(record, other, key, name, size):
    count = integer(record[name], 0, size)
    check((count == 0) == (record[key] == other[key]), "Bit count and digest disagree")
    return count


def proof(row):
    case = row["case"]
    b, m, _, h, _, _d, v = case["shape"]
    size = b * m * h * v
    lse_size = b * m * h
    plans = p.methods(case)
    allowed = [k for k in p.METHODS if plans[k]["bytes"] <= p.BUDGET]
    check(set(p.timed(case)) <= set(allowed), "Invalid timing group")
    n = plans["hf_stock"]["mn"][1]
    totals = {
        k: {
            "elements": 0,
            "lse_elements": 0,
            "same": 0,
            "same_lse": 0,
            "same_native": 0,
            "same_modes": 0,
            "changed_output": 0,
            "changed_lse": 0,
            "max_relative_l2": 0,
            "max_lse_difference": 0,
            "same_n": plans[k]["mn"][1] == n,
        }
        for k in allowed
    }
    check([r["seed"] for r in row["proof"]] == p.SEEDS, "Changed sample")
    fingerprints = set()
    for sample in row["proof"]:
        hashes(sample["qkv"], 3)
        hashes(sample["fp64"], 2)
        for hsh in [*sample["qkv"], *sample["fp64"]]:
            check(hsh not in fingerprints, "Reused input or reference")
            fingerprints.add(hsh)
        results = sample["methods"]
        check(set(results) == set(allowed), "Capacity or candidate mismatch")
        ref = results["hf_stock"]
        limit = 0.008 if case["dtype"] == "bf16" else 0.001
        for name, data in results.items():
            stats = totals[name]
            hashes([data["native"], data["no_lse"], data["lse"]], 3)
            check(data["replays"] == [data["no_lse"]] * 2, "Graph replay mismatch")
            out = changed(data, ref, "no_lse", "changed_output", size)
            lse = changed(data, ref, "lse", "changed_lse", lse_size)
            native = changed(data, ref, "native", "changed_native", size)
            modes = integer(data["between_modes"], 0, size)
            check(
                (modes == 0) == (data["no_lse"] == data["native"]), "Inconsistent modes"
            )
            if modes == 0:
                check(
                    data["relative_l2"] == data["plain_relative_l2"],
                    "Identical tensor with different error",
                )
            if not out:
                check(
                    data["plain_relative_l2"] == ref["plain_relative_l2"],
                    "Changed reference error",
                )
            if not native:
                check(data["relative_l2"] == ref["relative_l2"], "Changed native error")
            if not lse:
                check(
                    data["max_lse_difference"] == ref["max_lse_difference"],
                    "Changed LSE error",
                )
            stats["max_relative_l2"] = max(
                stats["max_relative_l2"],
                error(data["relative_l2"], limit),
                error(data["plain_relative_l2"], limit),
            )
            stats["max_lse_difference"] = max(
                stats["max_lse_difference"], error(data["max_lse_difference"], 0.03)
            )
            stats["elements"] += size
            stats["lse_elements"] += lse_size
            stats["changed_output"] += out
            stats["changed_lse"] += lse
            for metric, count in (
                ("same", out),
                ("same_native", native),
                ("same_lse", lse),
                ("same_modes", modes),
            ):
                stats[metric] += int(count == 0)
    for k in allowed:
        for field in ("native", "no_lse", "lse"):
            check(
                len({s["methods"][k][field] for s in row["proof"]}) == len(p.SEEDS),
                "Stale output",
            )
    return totals


def times(row, totals):
    case = row["case"]
    timing = row["timing"]
    counts = timing["pilot_ns"]
    names = p.timed(case)
    check(len(counts) == 3, "Incomplete pilot")
    for n in counts:
        integer(n, 1)
    passes = integer(timing["replays"], 1, 2048)
    check(
        passes == min(2048, math.ceil(120_000_000 / min(counts))),
        "Changed repeat count",
    )
    values = {name: [] for name in names}
    expected = p.schedule(case)
    records = timing["rows"]
    check(len(records) == len(expected), "Missing window")
    for record, (seed, order) in zip(records, expected, strict=True):
        check(
            record["order"] == order and record["seed"] == seed, "Wrong order or seed"
        )
        check(
            set(record["elapsed_ns"]) == set(record["after"]) == set(names),
            "Changed routes",
        )
        ref = row["proof"][p.SEEDS.index(seed)]["methods"]
        for name in names:
            check(
                record["after"][name] == ref[name]["no_lse"], "Different timed output"
            )
            values[name].append(
                integer(record["elapsed_ns"][name], 1) / (passes * p.DEPTH * 1000)
            )

    def paired(a, b):
        base = values[a]
        trial = values[b]
        ratios = [x / y for x, y in zip(base, trial, strict=True)]
        half = len(p.SEEDS)
        return {
            "rate": sum(base) / sum(trial),
            "wins": sum(t > 1 for t in ratios),
            "median_rate": statistics.median(ratios),
            "halves": [
                sum(base[j : j + half]) / sum(trial[j : j + half]) for j in (0, half)
            ],
        }

    return {
        "mean_us": {k: statistics.mean(t) for k, t in values.items()},
        "all_three_exact": all(totals[k]["same"] == len(p.SEEDS) for k in names),
        "hf_to_128": paired(names[0], names[1]),
        "hf_to_64": paired(names[0], names[2]),
        "row_128_to_64": paired(names[1], names[2]),
    }


def group(entries):
    return {
        "methods": len(entries),
        "trials": len(entries) * len(p.SEEDS),
        **{
            k: sum(r[k] for r in entries)
            for k in (
                "elements",
                "lse_elements",
                "same",
                "same_lse",
                "same_native",
                "same_modes",
                "changed_output",
                "changed_lse",
            )
        },
        **{
            k: max(r[k] for r in entries)
            for k in ("max_relative_l2", "max_lse_difference")
        },
    }


def summarize(doc):
    check(
        p.digest({k: v for k, v in doc.items() if k != "verified"}) == doc["verified"],
        "Changed measurement",
    )
    check(
        doc["pr_sources"] == p.FILES
        and doc["interfaces"] == p.INTERFACES
        and doc["hf"] == p.HUB
        and doc["dao"] == p.DAO,
        "Changed revision",
    )
    check(
        doc["sources"]
        == {n: p.sha(p.HERE / n) for n in ("flash_plan.py", "flash_run.py")},
        "Changed implementation",
    )
    check(
        (doc["torch"], doc["cuda"], doc["gpu"])
        == ("2.14.1+cu130", "13.0", "NVIDIA GB10"),
        "Different hardware or environment",
    )
    check(integer(doc["depth"]) == p.DEPTH, "Different graph depth")
    cases = p.verify_cases([row["case"] for row in doc["rows"]])
    rows = []
    for r, c in zip(doc["rows"], cases, strict=True):
        totals = proof(r)
        rows.append({"id": c["id"], "methods": totals, "timing": times(r, totals)})
    all_methods = [(n, z) for r in rows for n, z in r["methods"].items()]
    tiles = [z for n, z in all_methods if n.startswith("tile_")]
    return {
        "source": doc["verified"],
        "seeds": p.SEEDS,
        "cases": len(cases),
        "skipped": len(cases) * len(p.METHODS) - len(all_methods),
        "all": group([z for _, z in all_methods]),
        "same_n": group([z for z in tiles if z["same_n"]]),
        "different_n": group([z for z in tiles if not z["same_n"]]),
        "dao": group([z for n, z in all_methods if n == "dao_full"]),
        "timed_exact": sum(t["timing"]["all_three_exact"] for t in rows),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=p.HERE)
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    data = json.loads((a.folder / "flash.json").read_bytes())
    summary = summarize(data)
    path = a.folder / "flash-summary.json"
    if a.write:
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    check(p.digest(summary) == p.digest(json.loads(path.read_bytes())), "Stale report")
    print(summary["cases"], summary["all"]["trials"], summary["timed_exact"])
