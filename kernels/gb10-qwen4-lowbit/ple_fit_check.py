"""Offline audit for all 128 Qwen4 n-gram shards and a paired fitter study."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import evidence as ev
import retrieval_check
import survivor_check as control
import table_fit_check as tables

OUT = ev.OUT.parent / "ple-fit"
SOURCES = control.SOURCES | {"ple_fit_run.py", "ple_fit_check.py"}
TABLE = "e52d58cd0ffc769e2b2619f3697f19b137ddf9fc5a3e728c454bf75dfa5cc7d2"
FACTORS = ((2, True), (3, False), (2, False), (3, True))
ORDER = "ABDCBCADCDBADACB"
PROBES = 256
KEYS = ("weight", "high", "scale", "centroids")


def rotation(i):
    start = i % len(FACTORS)
    return FACTORS[start:] + FACTORS[:start]


def order(i):
    return ("AD", "DA", "DA", "AD")[i % 4]


def config(bits, signed):
    return f"w{bits}-" + ("signed" if signed else "positive")


def calls(n, bits, signed, arm):
    batches = (n + tables.CHUNK - 1) // tables.CHUNK
    searches = 2 * (int(signed) + 1) * batches
    fit = {}
    if arm in "BD":
        root = "trellis2" if bits == 2 else "trellis"
        fit = {root + "_first": searches // 2, root + "_pos": batches}
        if signed:
            fit[root + "_neg"] = batches
    paths = {f"survivor_ple{bits}": searches} if arm in "CD" else {}
    return {"fit": fit, "search": paths}


def verify(record, n, bits, signed, sequence):
    ev.check(
        record["rows"] == n
        and record["config"] == config(bits, signed)
        and set(record["packed"]) == set(KEYS),
        "Unexpected rows, case or tensors",
    )
    for v in record["packed"].values():
        ev.sha(v)
    digest = ev.fingerprint(record["packed"])
    times = {a: [] for a in sequence}
    for s, a in zip(record["runs"], sequence, strict=True):
        expected = calls(n, bits, signed, a)
        ev.check(
            s["arm"] == a
            and s["digest"] == digest
            and s["calls"] == expected
            and all(
                type(v) is int for part in s["calls"].values() for v in part.values()
            )
            and type(s["ns"]) is int
            and s["ns"] > 0,
            "Different output, launch count or unpaired sample",
        )
        times[a].append(s["ns"])
    return {a: median(v) for a, v in times.items()}


def paired(values):
    rows = len(values)
    totals = {a: sum(v[a] for v in values) for a in values[0]}
    ratios = [v["A"] / v["D"] for v in values]
    drop = [(totals["A"] - v["A"]) / (totals["D"] - v["D"]) for v in values]
    return {
        "ns": totals,
        "a_over_d": totals["A"] / totals["D"],
        "a_over_b": totals["A"] / totals["B"] if "B" in totals else None,
        "median_ratio": median(ratios),
        "min_ratio": min(ratios),
        "omit_one_range": [min(drop), max(drop)],
        "d_faster": sum(v > 1 for v in ratios),
        "pairs": rows,
    }


def check_full(full):
    ev.check(
        len(full) == 128 and ev.fingerprint([v["source"] for v in full]) == TABLE,
        "Different checkpoint shard order or bytes",
    )
    out = {p: [] for p in FACTORS}
    negative = Counter()
    for i, v in enumerate(full):
        ev.check(v["shard"] == i, "Wrong shard")
        for record, (bits, signed) in zip(v["records"], rotation(i), strict=True):
            item = verify(record, tables.BLOCK, bits, signed, order(i))
            ev.sha(record["decoded"])
            ev.check(
                record["checked_rows"] == PROBES
                and type(record["negative"]) is int
                and 0 <= record["negative"] <= (tables.BLOCK if signed else 0),
                "Invalid signed rows or lookup coverage",
            )
            pair = (bits, signed)
            out[pair].append(item)
            negative[pair] += record["negative"]
    result = {}
    for (bits, signed), values in out.items():
        data = paired(values)
        for seq in ("AD", "DA"):
            part = [v for i, v in enumerate(values) if order(i) == seq]
            data[seq] = sum(v["A"] for v in part) / sum(v["D"] for v in part)
        result[config(bits, signed)] = {
            **data,
            "rows": tables.ROWS,
            "values": tables.ROWS * 128,
            "lookup_rows": PROBES * 128,
            "row_bytes": tables.ROWS * (16 * bits + 2),
            "table_bytes": 2 * (16 << bits),
            "negative": negative[bits, signed],
        }
    return result


def check_samples(samples, prior):
    archive = {
        tuple(r["sample"][1:4]): r for r in prior["samples"] if r["sample"][0] == "ple"
    }
    grouped = {p: [] for p in FACTORS}
    n_total = 0
    for i, (record, (shard, chunk)) in enumerate(
        zip(samples, tables.SLICES, strict=True)
    ):
        n = min(tables.CHUNK, tables.BLOCK - chunk * tables.CHUNK)
        n_total += n
        ev.check((record["shard"], record["chunk"]) == (shard, chunk), "Moved sample")
        for z, (bits, signed) in zip(record["records"], rotation(i), strict=True):
            item = verify(z, n, bits, signed, ORDER)
            group = archive[bits, shard, chunk]
            ev.check(
                group["source"] == ev.fingerprint([record["source"]])
                and group["sample"][-1] == n * 128,
                "Different prior slice",
            )
            if signed:
                ev.check(
                    group["result"] == ev.fingerprint(z["packed"]),
                    "Different signed payload",
                )
            grouped[bits, signed].append(item)
    return {
        config(*p): {**paired(v), "values": n_total * 128} for p, v in grouped.items()
    }


def audit(d, inputs, git):
    prior = ev.read(inputs / "survivor" / "result.json")
    control.compare(prior, inputs, git)
    retrieval_check.provenance(d, prior, SOURCES, git, builds=(ev.HERE,))
    ev.check(
        d["previous"] == prior["verified"]
        and d["table"]
        == ev.read(inputs / "host-grams" / "summary.json")["n_gram_table"]
        == TABLE
        and d["order"] == ORDER
        and d["warmup"] == "ABCD"
        and type(d["peak"]) is int
        and d["peak"] > 0,
        "Missing references or warmup",
    )
    return {
        "full": check_full(d["full"]),
        "samples": check_samples(d["samples"], prior),
        "peak": d["peak"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = audit(ev.read(a.folder / "result.json"), a.inputs, a.git)
    path = a.folder / "summary.json"
    expected = json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if a.write:
        path.write_text(expected)
    ev.check(path.read_bytes() == expected.encode(), "Different PLE conversion summary")
    for k, v in data["full"].items():
        print(k, v["a_over_d"], v["d_faster"])


if __name__ == "__main__":
    main()
