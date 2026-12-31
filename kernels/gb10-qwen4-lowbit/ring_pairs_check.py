"""Verify two-pass cyclic encoder results against the archived 40-layer sample."""

import argparse
import hashlib
import statistics
from pathlib import Path

import cyclic_check
import evidence as ev
import retrieval_check
import ring_check as prior

SOURCES = prior.SOURCES | {"ring_pairs_check.py"}
OUT = ev.OUT.parent / "ring-pairs"
LAYERS = tuple(range(40))
REPLAYS = 8
TRITON = ("t1", "t2", "t4", "t8")
METHODS = (*TRITON, "rust", "pairs")
ROTATIONS = [METHODS[k:] + METHODS[:k] for k in range(len(METHODS))]
ORDER = sum(ROTATIONS, ())
ORDER += ORDER[::-1]
PACK_ORDER = tuple("rust" if key == "A" else "pairs" for key in "ABBABAAB")


def medians(rows, order, *, integral=False):
    ev.check(
        isinstance(rows, list)
        and all(isinstance(r, list) and len(r) == 2 for r in rows)
        and tuple(name for name, _ in rows) == order
        and all(
            ev.finite(t) and t > 0 and (not integral or type(t) is int) for _, t in rows
        ),
        "Unexpected timing sequence",
    )
    return {
        name: statistics.median(t for k, t in rows if k == name)
        for name in dict.fromkeys(order)
    }


def compare(row, old):
    # Every non-timing field includes the original input and both BF16
    # outputs, scale hashes, dimensions, panel counts and error measures.
    def payload(x):
        return {k: v for k, v in x.items() if k != "timing"}

    ev.check(payload(row) == payload(old), "Different weights, paths or decoded bits")
    t = row["timing"]
    ev.check(
        isinstance(t, dict)
        and set(t) == {"symbols_sha256", "times_us", "pack_ns", "buffer_sha256"},
        "Missing timing data",
    )
    ev.sha(t["symbols_sha256"])
    if old["timing"] is not None:
        ev.check(
            t["symbols_sha256"] == old["timing"]["symbols_sha256"],
            "Different archived symbols",
        )
    digests = t["buffer_sha256"]
    ev.check(
        set(digests) == {"low", "high", "scale", "bias", "column"},
        "Missing packed buffer",
    )
    for value in digests.values():
        ev.sha(value)
    ev.check(
        [digests[k] for k in ("scale", "column", "bias")] == row["stable_sha256"][1]
        and (digests["high"] == hashlib.sha256(b"").hexdigest()) == (row["bits"] == 2),
        "Changed packed buffer",
    )
    times = medians(t["times_us"], ORDER)
    pack = medians(t["pack_ns"], PACK_ORDER, integral=True)
    best = min(TRITON, key=times.get)
    return dict(
        layer=row["layer"],
        expert=row["expert"],
        part=row["part"],
        bits=row["bits"],
        paths=row["values"] // 32,
        **{k + "_us": v for k, v in times.items()},
        fastest_triton_warps=int(best[-1]),
        vs_triton=times[best] / times["pairs"],
        vs_rust=times["rust"] / times["pairs"],
        pack_rust_ms=pack["rust"] / 1e6,
        pack_pairs_ms=pack["pairs"] / 1e6,
        pack_speedup=pack["rust"] / pack["pairs"],
    )


def aggregate(times):
    for bits in (2, 3):
        for part in ("gate_up", "down", "both"):
            rows = [
                r
                for r in times
                if r["bits"] == bits and (part == "both" or r["part"] == part)
            ]
            ev.check(len(rows) == (80 if part == "both" else 40), "Missing matrix")

            def total(key, rows=rows):
                return sum(r[key] for r in rows)

            fastest = sum(r[f"t{r['fastest_triton_warps']}_us"] for r in rows)
            yield {
                "bits": bits,
                "part": part,
                "matrices": len(rows),
                "paths": total("paths"),
                "pairs_us": total("pairs_us"),
                "triton_us": fastest,
                "rust_us": total("rust_us"),
                "vs_triton": fastest / total("pairs_us"),
                "vs_rust": total("rust_us") / total("pairs_us"),
                "beat_triton": sum(r["vs_triton"] > 1 for r in rows),
                "beat_rust": sum(r["vs_rust"] > 1 for r in rows),
                "pack_rust_ms": total("pack_rust_ms"),
                "pack_pairs_ms": total("pack_pairs_ms"),
                "pack_speedup": total("pack_rust_ms") / total("pack_pairs_ms"),
                "pack_wins": sum(r["pack_speedup"] > 1 for r in rows),
            }


def report(data, folder, git):
    reference = ev.read(folder / "reference.json")
    retrieval_check.provenance(data, reference, SOURCES, git, builds=(ev.HERE,))
    old = ev.read(prior.OUT / "sample.json")
    prior.report(old, folder, git)
    rows = data["rows"]
    cyclic_check.validate(rows)
    times = [
        compare(row, control) for row, control in zip(rows, old["rows"], strict=True)
    ]
    return {
        "encode.csv": prior.render(times),
        "summary.csv": prior.render(list(aggregate(times))),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = report(ev.read(args.folder / "sample.json"), args.records, args.git)
    for name, contents in result.items():
        path = args.folder / name
        if args.write:
            path.write_text(contents)
        ev.check(path.read_bytes() == contents.encode(), "Stale " + name)
    print(result["summary.csv"], end="")
