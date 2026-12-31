"""Audit paired CUDA Rust scans at operator level and in 40-layer Qwen4."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import expert_rows_check as rows
import retrieval_check
import search_check

COMMON = rows.common
OUT = ev.OUT.parent / "delta-scan"
SOURCES = rows.SOURCES | {"delta_scan_check.py", "delta_scan_run.py"}
INPUTS = {
    "256": [202500, "3b54ad52ca68c0ca53818ad22b079c61c33d91abff5679aa80ae1d9d0f10df2d"],
    "1025": [
        221000,
        "891b91b014f8a042d56c0a9aba889cf0d938fce444344f20534a930db237d696",
    ],
    "4096": [40000, "dea1d0a709750f447a5a5d2a41fb8678d3a39a5f194fc34331a5fc91f3efc429"],
    "8192": [50100, "3738540a7711bb72262ac47170d33e2ebd7f90e5b1e2d7ba12cf45d69d9f00d3"],
    "16384": [
        72000,
        "15e02172a97097b977ba217d26c9271c12df602c5016a72b18f57b4bd26be690",
    ],
    "30720": [
        135500,
        "7d3b62c631feb113335d18d568fa64c47eb3292f8ffd59b9941b0287b0f68c43",
    ],
}
ORDER = "ABBABAAB" * 2
MICRO = ORDER * 2
PROFILES = rows.PROFILES


def width(n):
    return max(1, min(16, 4096 // n))


def pairs(samples, order, unit):
    ev.check(
        len(samples) == len(order) and all(ev.finite(t) and t > 0 for t in samples),
        "Incomplete or invalid timing",
    )
    a, b = [], []
    for i in range(0, len(samples), 2):
        pair = dict(zip(order[i : i + 2], samples[i : i + 2], strict=True))
        a.append(pair["A"] / unit)
        b.append(pair["B"] / unit)
    x, y = median(a), median(b)
    return {
        "A": x,
        "B": y,
        "ratio": x / y,
        "wins": sum(v < u for u, v in zip(a, b, strict=True)),
        "deltas": [u - v for u, v in zip(a, b, strict=True)],
        "sums": [sum(a), sum(b)],
    }


def operator(n, data):
    ev.check(
        data["length"] == n
        and data["order"] == MICRO
        and data["batch"] == width(n)
        and data["elements"] == [n * 4096, 32 * 128 * 128]
        and data["calls"] == {"delta_scan": width(n)}
        and set(data["digests"]) == {"loop", "triton", "rust"}
        and len(data["digests"]["loop"]) == 2
        and data["digests"]["loop"]
        == data["digests"]["triton"]
        == data["digests"]["rust"],
        "Wrong scan precision, dispatch, order or output",
    )
    for digest in data["digests"]["loop"]:
        ev.sha(digest)
    return pairs(data["elapsed_ms"], MICRO, width(n) / 1000)


def trial(n, records):
    ev.check(len(records) == len(ORDER), "Missing runs")
    proof = records[0]["proof"]
    size = rows.proof(proof, n)
    for arm, row in zip(ORDER, records, strict=True):
        rows.timing(row, str(n), "A", n)
        ev.check(
            row["arm"] == arm
            and row["calls"] == ({"delta_scan": 30} if arm == "B" else {})
            and row["proof"] == proof,
            "Changed implementation, tokens, logits or final cache",
        )
    return {
        "first_ms": pairs([r["first_ns"] for r in records], ORDER, 1e6),
        "wall_ms": pairs([r["total_ns"] for r in records], ORDER, 1e6),
        "peak": {a: max(r["peak"] for r in records if r["arm"] == a) for a in "AB"},
        "cache": size,
    }


def audit(d, refs, profile, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    native = profile == "reference"
    ev.check(
        d["profile"] == profile
        and d["settings"] == ({} if native else rows.settings(profile))
        and d["steps"] == rows.STEPS
        and d["corpus"] == rows.CORPUS
        and d["model_cache"] == refs[3]
        and d["control"] == ev.fingerprint(refs[0 if native else 1])
        and list(d["cases"]) == list(INPUTS)
        and list(d["micro"]) == (list(INPUTS) if profile == "channel4" else [])
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Unexpected protocol, checkpoint or coverage",
    )
    results = {}
    if d["micro"]:
        results["kernel_us"] = {
            key: operator(int(key), v) for key, v in d["micro"].items()
        }
    if native:
        for key, x in d["cases"].items():
            ev.check(x["input"] == INPUTS[key], "Different native input")
            rows.proof(x["proof"], int(key))
        return results
    by_length = {}
    for key, x in d["cases"].items():
        ev.check(x["input"] == INPUTS[key], "Wrong text tokens")
        by_length[key] = trial(int(key), x["runs"])
    results["by_length"] = by_length
    for metric in ("first_ms", "wall_ms"):
        a, b = (sum(r[metric]["sums"][i] for r in by_length.values()) for i in range(2))
        results[metric] = {
            "sums": [a, b],
            "ratio": a / b,
            "wins": sum(r[metric]["wins"] for r in by_length.values()),
        }
    return results


def compare(d, native):
    ev.check(
        d["build"] == native["build"]
        and d["profile"] == "lossless-plus"
        and native["profile"] == "reference",
        "Changed reference pair",
    )
    for k in INPUTS:
        item = native["cases"][k]
        ev.check(
            d["cases"][k]["input"] == item["input"]
            and all(r["proof"] == item["proof"] for r in d["cases"][k]["runs"]),
            f"Changed native IDs, logits or cache at {k}",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    COMMON.q.args(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    out = {}
    build = None
    for profile in PROFILES:
        refs = COMMON.references(a, profile)
        d = ev.read(a.folder / (profile + ".json"))
        out[profile] = audit(d, refs, profile, a.git)
        if build is None:
            build = d["build"]
        ev.check(d["build"] == build, "Mixed kernel packages")
        if profile == "lossless-plus":
            native = ev.read(a.folder / "reference.json")
            audit(native, refs, "reference", a.git)
            compare(d, native)
        print(profile, out[profile]["first_ms"], out[profile]["wall_ms"])
    dest = a.folder / "summary.json"
    raw = json.dumps(out, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if a.write:
        dest.write_text(raw)
    ev.check(dest.read_text() == raw, "Stale scan measurements")


if __name__ == "__main__":
    main()
