"""Offline checks for loading and bit-preserving CUDA Rust BF16 packing."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import delta_scan_check as scan
import evidence as ev
import retrieval_check
import search_check

OUT = ev.OUT.parent / "lossless-import"
SOURCES = scan.SOURCES | {
    "lossless_import_bits.py",
    "lossless_import_check.py",
    "lossless_import_run.py",
}
PROFILE = "lossless-plus"
ORDER = "ABCDDCBA"
MODES = {
    "A": (False, None),
    "B": (True, None),
    "C": (True, "mmap"),
    "D": (True, "pread"),
}
KEYS = ("256", "8192")
N = 54_799_302_656
PIECE = 1 << 28
REGIONS = {
    2**21: 162,
    160003584: 128,
    2**23: 70,
    2**29: 40,
    2**28: 40,
    2**24: 40,
    508559360: 1,
}
SIGNATURE = "0cab3b002fb619f9c35137fe0a75d007fa88ce7caa4c19c1e51d97f9416fcd49"
READS = {"BF16": 1432, "I64": 3}
BYTES = 111_929_274_360
PREFIX = "model.language_model.layers."
MICRO = {
    PREFIX + "0.linear_attn.in_proj_qkv.weight": 2**24,
    PREFIX + "1.ple.ple_embedding.ngram_embedding.shard_0.weight": 160003584,
    PREFIX + "0.mlp.experts.gate_up_proj": 2**29,
}
FIELDS = ("low", "high", "tags", "literals")


def options(slot):
    mode = ORDER[int(slot)] if slot != "verify" else "D"
    rust, backend = MODES[mode]
    return {"rust_pack": rust, "direct_read": backend, "dense": "extended"}


def control(a):
    refs = scan.COMMON.references(a, PROFILE)
    d = ev.read(a.scan / (PROFILE + ".json"))
    native = ev.read(a.scan / "reference.json")
    scan.audit(d, refs, PROFILE, a.git)
    scan.audit(native, refs, "reference", a.git)
    scan.compare(d, native)
    return refs[0], native


def sizes(literals):
    ev.check(
        type(literals) is int and 0 < literals < N // 128, "Unexpected literal count"
    )
    return {"low": N, "high": N // 2, "tags": N // 32, "literals": 128 * literals}


def coverage(d):
    ev.check(
        d["signature"] == SIGNATURE
        and d["reads"] == READS
        and d["input_bytes"] == BYTES
        and d["readers"] == ["clone", "mmap", "pread"]
        and d["reconstructed"] == N,
        "Incomplete or changed BF16 and I64 checkpoint",
    )
    regions = Counter()
    literals = 0
    for row in d["segments"]:
        elements, prior, count = row
        ev.check(
            all(type(v) is int for v in row)
            and elements > 0
            and elements % 128 == 0
            and 0 <= count <= elements // 128
            and prior >= 0,
            "Invalid segment",
        )
        regions[elements] += 1
        literals += count
    expected = Counter()
    for size, copies in REGIONS.items():
        full, tail = divmod(size, PIECE)
        if full:
            expected[PIECE] += full * copies
        if tail:
            expected[tail] += copies
    ev.check(regions == expected and sum(regions.values()) == 522, "Wrong split")
    cursor = 0
    shapes = Counter()
    for size, pieces in d["tables"]:
        ev.check(type(pieces) is int and pieces > 0, "Missing parts")
        r = d["segments"][cursor : cursor + pieces]
        offset = 0
        for _, prior, count in r:
            ev.check(prior == offset, "Out-of-order literals")
            offset += count
        ev.check(
            type(size) is int and len(r) == pieces and sum(x[0] for x in r) == size,
            "Table overrun",
        )
        cursor += pieces
        shapes[size] += 1
    expected = REGIONS.copy()
    expected[expected.pop(160003584) * 160003584] = 1
    ev.check(
        shapes == expected and cursor == 522 and d["bytes"] == sizes(literals),
        "Incomplete packed checkpoint",
    )
    return literals


def micro(data):
    ev.check(data.keys() == MICRO.keys(), "Unmeasured matrix")
    report = {}
    for name, size in MICRO.items():
        row = data[name]
        ev.check(
            row["n"] == size
            and row["order"] == scan.ORDER
            and row["A"] == row["B"]
            and set(row["A"]) == set(FIELDS),
            "Wrong real matrix comparison",
        )
        for value in row["A"].values():
            ev.sha(value)
        ev.sha(row["source"])
        report[name] = scan.pairs(row["ns"], scan.ORDER, 1e6)
    return report


def timestamps(data):
    for key in ("load_ns", "prepare_ns", "peak_load", "peak_both"):
        ev.check(type(data[key]) is int and data[key] > 0, "Invalid timing or peak")
    ev.check(data["peak_both"] >= data["peak_load"], "Invalid peak")
    for snap in ("before", "loaded", "prepared"):
        row = data[snap]
        ev.check(
            set(row) == {"major", "minor", "read_bytes", "swap_kib", "rss_kib"}
            and all(type(v) is int and v >= 0 for v in row.values()),
            "Invalid host counters",
        )
    for k in ("major", "minor", "read_bytes"):
        ev.check(
            data["before"][k] <= data["loaded"][k] <= data["prepared"][k],
            "Invalid host delta",
        )


def audit(d, slot, refs, git):
    reference, native = refs
    retrieval_check.provenance(d, reference, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["slot"] == slot
        and d["options"] == options(slot)
        and d["settings"] == scan.rows.settings(PROFILE)
        and d["corpus"] == scan.rows.CORPUS
        and d["native"] == ev.fingerprint(native)
        and d["tables"] == 354
        and list(d["cases"]) == list(KEYS)
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Missing controls or changed build",
    )
    for key, row in d["cases"].items():
        scan.rows.proof(row["proof"], int(key))
        ev.check(
            row["calls"] == {"delta_scan": 30}
            and row["proof"] == native["cases"][key]["proof"]
            and row["input"] == scan.INPUTS[key],
            "Changed full-model output",
        )
    if slot == "verify":
        count = coverage(d["verification"])
        ev.check(d["timing"] is None and d["bytes"] == sizes(count), "Mixed timing")
        return micro(d["micro"])
    ev.check(d["verification"] is None and d["micro"] is None, "Timed reference")
    timestamps(d["timing"])


def summary(rows):
    ev.check(len(rows) == len(ORDER), "Missing import timing")
    table = {}
    for mode in MODES:
        times = [r for r, m in zip(rows, ORDER, strict=True) if m == mode]
        load = [t["load_ns"] / 1e9 for t in times]
        ready = [(t["load_ns"] + t["prepare_ns"]) / 1e9 for t in times]
        table[mode] = {
            "load_s": load,
            "ready_s": ready,
            "median_load_s": median(load),
            "median_ready_s": median(ready),
            "peak_load": max(t["peak_load"] for t in times),
            "peak_both": max(t["peak_both"] for t in times),
            "major_load": [t["loaded"]["major"] - t["before"]["major"] for t in times],
            "read_bytes_load": [
                t["loaded"]["read_bytes"] - t["before"]["read_bytes"] for t in times
            ],
        }
        for metric in ("load", "ready"):
            key = "median_" + metric + "_s"
            table[mode][metric + "_ratio"] = table["A"][key] / table[mode][key]
    return table


def args(p):
    scan.COMMON.q.args(p)
    p.add_argument("--scan", type=Path, default=scan.OUT)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    refs = control(a)
    proof = ev.read(a.folder / "verify.json")
    out = {"encode_ms": audit(proof, "verify", refs, a.git), "bytes": proof["bytes"]}
    rows = []
    for i in range(len(ORDER)):
        d = ev.read(a.folder / f"{i}.json")
        audit(d, str(i), refs, a.git)
        ev.check(
            d["bytes"] == proof["bytes"] and d["build"] == proof["build"],
            "Mixed layout or builds",
        )
        rows.append(d["timing"])
    out["modes"] = summary(rows)
    path = a.folder / "summary.json"
    raw = json.dumps(out, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Stale import report")
    for k, row in out["modes"].items():
        print(k, row["load_s"], row["ready_s"])


if __name__ == "__main__":
    main()
