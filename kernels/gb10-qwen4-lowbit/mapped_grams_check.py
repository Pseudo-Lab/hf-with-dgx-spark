"""Audit fresh starts and warm requests with file-backed Qwen4 n-gram rows."""

import argparse
import json
from pathlib import Path

import evidence as ev
import lossless_import_check as old
import retrieval_check
import search_check

OUT = ev.OUT.parent / "mapped-grams"
SOURCES = old.SOURCES | {"mapped_grams_check.py", "mapped_grams_run.py"}
ORDER = "ABBA"
KEYS = ("256", "8192", "30720")
ROWS = 160003584
ELEMENTS = ROWS * 128
POINTER_BYTES = 128 * 8


def options(i):
    return {"dense": "extended", "rust_pack": True, "mapped_grams": ORDER[i] == "B"}


def control(a):
    refs = old.control(a)
    d = ev.read(a.packed / "verify.json")
    old.audit(d, "verify", refs, a.git)
    return *refs, d


def packed_sizes(d, mapped):
    raw = dict(d["bytes"])
    if mapped:
        v = d["verification"]
        ev.check(v["tables"][-1] == [ELEMENTS, 128], "Missing n-gram table")
        parts = v["segments"][-128:]
        ev.check(all(p[0] == ELEMENTS // 128 for p in parts), "Unexpected cuts")
        raw["low"] -= ELEMENTS
        raw["high"] -= ELEMENTS // 2
        raw["tags"] -= ELEMENTS // 32
        raw["literals"] -= sum(128 * p[2] for p in parts)
    return raw


def memory(x):
    ev.check(
        set(x) == {"available_kib", "cached_kib", "file_rss_kib", "anon_rss_kib"}
        and all(type(z) is int and z >= 0 for z in x.values()),
        "Invalid Linux memory sample",
    )


def audit(d, i, refs, git):
    return validate(d, i, refs, git, options(i), SOURCES)


def validate(d, i, refs, git, expected, sources):
    source, native, packed = refs
    retrieval_check.provenance(d, source, sources, git, builds=search_check.BUILDS)
    mapped = expected["mapped_grams"]
    ev.check(
        type(d["slot"]) is int
        and d["slot"] == i
        and d["options"] == expected
        and d["options"]["mapped_grams"] is mapped
        and d["options"]["rust_pack"] is True
        and d["settings"] == old.scan.rows.settings(old.PROFILE)
        and d["corpus"] == old.scan.rows.CORPUS
        and d["native"] == ev.fingerprint(native)
        and d["packed"] == ev.fingerprint(packed)
        and d["tables"] == 354 - int(mapped)
        and d["bytes"] == packed_sizes(packed, mapped)
        and d["mapped_bytes"] == int(mapped) * ELEMENTS * 2
        and d["address_bytes"] == int(mapped) * POINTER_BYTES
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Wrong model, n-gram storage or settings",
    )
    t = d["timing"]
    old.timestamps(t)
    memory(d["before"])
    memory(d["prepared"])
    ev.check(
        type(t["start_ns"]) is int
        and t["start_ns"] >= t["load_ns"] + t["prepare_ns"]
        and t["peak_both"] >= sum(d["bytes"].values()),
        "Invalid decoder start",
    )
    ev.check(len(d["cases"]) == 2 * len(KEYS), "Incomplete replay")
    previous = t["prepared"]
    for key, row in zip(KEYS * 2, d["cases"], strict=True):
        old.scan.rows.timing(row, key, "A", int(key))
        old.scan.rows.proof(row["proof"], int(key))
        memory(row["memory"])
        snapshot = row["host"]
        ev.check(
            set(snapshot) == set(previous)
            and all(type(v) is int and v >= 0 for v in snapshot.values())
            and all(
                snapshot[k] >= previous[k] for k in ("minor", "major", "read_bytes")
            ),
            "Invalid per-request I/O",
        )
        previous = snapshot
        ev.check(
            row["calls"] == {"delta_scan": 30}
            and row["proof"] == native["cases"][key]["proof"]
            and row["input"] == old.scan.INPUTS[key]
            and row["peak"] >= sum(d["bytes"].values()),
            "Changed 40-layer output",
        )
    return values(d)


def values(d):
    t = d["timing"]
    c = d["cases"]
    data = {
        "load_s": t["load_ns"] / 1e9,
        "prepared_s": (t["load_ns"] + t["prepare_ns"]) / 1e9,
        "decoder_s": t["start_ns"] / 1e9,
        "first_token_s": (t["start_ns"] + c[0]["first_ns"]) / 1e9,
        "first_done_s": (t["start_ns"] + c[0]["total_ns"]) / 1e9,
        "six_s": (t["start_ns"] + sum(x["total_ns"] for x in c)) / 1e9,
        "prepare_peak_gib": t["peak_both"] / 2**30,
        "peak_gib": max(t["peak_both"], *(x["peak"] for x in c)) / 2**30,
        "read_load_gib": (t["loaded"]["read_bytes"] - t["before"]["read_bytes"])
        / 2**30,
        "read_all_gib": (c[-1]["host"]["read_bytes"] - t["before"]["read_bytes"])
        / 2**30,
        "max_rss_file_gib": max(x["memory"]["file_rss_kib"] for x in c) / 2**20,
        "min_available_gib": min(x["memory"]["available_kib"] for x in c) / 2**20,
    }
    for i, x in enumerate(c):
        key = ("first_" if i < len(KEYS) else "repeat_") + x["case"]
        data[key + "_ttft_s"] = x["first_ns"] / 1e9
        data[key + "_total_s"] = x["total_ns"] / 1e9
    return data


def summary(rows):
    ev.check(len(rows) == len(ORDER), "Expected four starts")
    result = {}
    for k in rows[0]:
        a, b = ([r[k] for j, r in enumerate(rows) if ORDER[j] == v] for v in "AB")
        result[k] = {
            "A": a,
            "B": b,
            "delta": (sum(a) - sum(b)) / 2,
            "ratio": sum(a) / sum(b) if sum(b) else None,
            "paired": [x / y if y else None for x, y in zip(a, b, strict=True)],
        }
    return result


def args(p):
    old.scan.COMMON.q.args(p)
    p.add_argument("--scan", type=Path, default=old.scan.OUT)
    p.add_argument("--packed", type=Path, default=old.OUT)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    refs = control(a)
    raw = [ev.read(a.folder / f"{i}.json") for i in range(len(ORDER))]
    ev.check(all(d["build"] == raw[0]["build"] for d in raw), "Mixed packages")
    rows = summary([audit(d, i, refs, a.git) for i, d in enumerate(raw)])
    text = json.dumps(rows, indent=2, allow_nan=False, sort_keys=True) + "\n"
    out = a.folder / "summary.json"
    if a.write:
        out.write_text(text)
    ev.check(out.read_text() == text, "Stale mapped n-gram results")
    for k in ["first_token_s", "six_s", "peak_gib"]:
        print(k, rows[k])


if __name__ == "__main__":
    main()
