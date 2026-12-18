"""Recalculate 2/3-bit throughput only against an exact 4-bit carrier."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import progressive_fit as fit
import retrieval_check as provenance

OUT = fit.OUT.parent / "progressive-gpu"
SOURCES = {
    "progressive.rs",
    "progressive_fit.py",
    "p4_fit.py",
    "progressive_run.py",
    "progressive_check.py",
    "record.py",
    "accuracy.py",
    "retrieval_check.py",
}
WIDTH = (1, 4, 8)
N = 128
LAYER = 20
SHAPES = {"gate_up_proj": (1024, 2048), "down_proj": (2048, 512)}
ORDER = "ABBA" + "BAAB" + "ABBA" + "BAAB"
REPLAY = 8


def positive(n):
    return type(n) is int and n > 0


def times(t, bits, positions):
    calls = N // (positions * 8)
    ev.check(
        t["order"] == ORDER
        and len(t["ns"]) == len(ORDER)
        and t["replays"] == REPLAY
        and t["calls"] == calls
        and all(positive(n) for n in t["ns"])
        and t["equal"] == t["reference"] == t["carrier"]
        and t["elements"] == t["m"] * N
        and t["bytes"] * 4 == t["carrier_bytes"] * bits
        and all(positive(t[k]) for k in ("bytes", "carrier_bytes", "m", "elements")),
        "Changed width, output, byte count or timing",
    )
    for k in ("reference", "x", "ids"):
        ev.sha(t[k])
    split = {
        k: [
            n / (REPLAY * calls * 1e3)
            for mode, n in zip(ORDER, t["ns"], strict=True)
            if mode == k
        ]
        for k in "AB"
    }
    m = [median(split[key]) for key in "AB"]
    return {
        "carrier_us": m[0],
        "prefix_us": m[1],
        "speedup": m[0] / m[1],
        "faster": sum(x > y for x, y in zip(split["A"], split["B"], strict=True)),
        "tested": len(split["A"]),
    }


def audit(d, root, git):
    ref = ev.read(root / "lowbit/reference.json")
    provenance.provenance(d, ref, SOURCES, git, builds=(ev.HERE,))
    data = ev.read(root / "progressive/fit.json")
    fit.audit(data)
    anchor = data["modes"]["joint"]
    ev.check(
        d["fit"] == fit.SPEC
        and d["weight"] == anchor["weight"]
        and d["layer"] == LAYER
        and d["sample"] == data["samples"][1]
        and d["prefixes"] == anchor["replay"]
        and d["experts"] == [128, 256]
        and set(d["panels"]) == set(SHAPES)
        and positive(d["peak"])
        and d["order"] == ORDER,
        "Changed source weights, code packing or held-out reconstruction",
    )
    out = {}
    for key, (m, k) in SHAPES.items():
        item = d["panels"][key]
        ev.check(
            item["shape"] == [N, m, k]
            and set(item["widths"]) == {"2", "3"}
            and len(item["encode_ns"]) == 3
            and all(positive(v) for v in item["encode_ns"]),
            "Missing projection or conversion",
        )
        for name in ("input", "packed"):
            ev.sha(item[name])
        base = out[key] = {"encode_ms": median(item["encode_ns"]) / 1e6, "results": {}}
        shared = {}
        for w, row in item["widths"].items():
            bits = int(w)
            ev.check(
                set(row["cases"]) == set(map(str, WIDTH))
                and row["levels"] == anchor["books"][w]
                and row["packed"] == row["carrier_packed"]
                and row["book_bytes"] == (64 if bits == 2 else 256)
                and row["table_bytes"] == 256
                and row["materialized"] == row["carrier_materialized"],
                "Incompatible reconstruction values",
            )
            for name in ("packed", "materialized"):
                ev.sha(row[name])
            results = base["results"][w] = {}
            for positions, sample in row["cases"].items():
                pair = sample["x"], sample["ids"]
                ev.check(
                    sample["m"] == m
                    and sample["bytes"] == N * m * k * bits // 8
                    and shared.setdefault(positions, pair) == pair,
                    "Changed inputs or packed size",
                )
                results[positions] = times(sample, bits, int(positions))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = audit(ev.read(args.folder / "result.json"), args.inputs, args.git)
    path = args.folder / "summary.json"
    summary = json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if args.write:
        path.write_bytes(summary.encode())
    ev.check(path.read_bytes() == summary.encode(), "Timing aggregate changed")
    print(result)
