"""CUPTI node accounting in three complete eight-step periods at 32 slots."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import evidence as ev
import retrieval_check
import search_check
import state_vector_check as ab
import vocab32_check as w

OUT = w.OUT.parent / "decode-windows"
SOURCES = ab.SOURCES | {
    "kernel_time.py",
    "decode_windows_run.py",
    "decode_windows_check.py",
}
STARTS = (8, 248, 496)
COUNT = 8
ORDER = ("scalar", "both")


def required(vector):
    prefix = "w3_vector_tiles_" if vector else "w3_planar_tiles_"
    return {
        "vocab4_d32": 1,
        "panel_i8_paired_2048_32": 40,
        "panel_i8_paired_4096_32": 40,
        ("batch_delta16_v8" if vector else "batch_delta16_l8"): 120,
        ("gather_tile_vectors_live" if vector else "gather_tiles_live"): 40,
        prefix + "up": 40,
        prefix + "down": 40,
    }


def window(z, vector, start):
    ev.check(z["start"] == start and z["count"] == COUNT, "Missing period")
    items = z["by_name"]
    expected = required(vector)
    excluded = required(not vector).keys() - expected.keys()
    calls = ns = 0
    for name, (n, t) in items.items():
        ev.check(
            re.fullmatch("[a-zA-Z_][a-zA-Z0-9_]{0,94}", name)
            and type(n) is int
            and n > 0
            and type(t) is int
            and t >= 0,
            "Invalid symbol or duration",
        )
        calls += n
        ns += t
    ev.check(
        calls == z["calls"] and ns == z["kernel_ns"] and ns > 0, "Bad device totals"
    )
    ev.check(not (items.keys() & excluded), "Wrong projection")
    for k, n in expected.items():
        ev.check(
            k in items and items[k][0] == n * COUNT and items[k][1] > 0,
            "Incomplete trace for " + k,
        )
    return ns


def summary(windows, vector):
    combined = Counter()
    totals = []
    for z, start in zip(windows, STARTS, strict=True):
        totals.append(window(z, vector, start) / COUNT / 1e6)
        combined.update({k: t for k, (_, t) in z["by_name"].items()})
    total = combined.total()
    den = len(STARTS) * COUNT * 1e6
    return {
        "kernel_ms_per_step": total / den,
        "by_period_ms": totals,
        "kernels": [[k, v / den, 100 * v / total] for k, v in combined.most_common()],
    }


def audit(d, source, git):
    refs, prior = source
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["status"] == prior["verified"]
        and d["cache"] == refs[3]
        and d["settings"] == w.preset.ab.local.settings(w.wide.PROFILE)
        and d["traces"] == ev.fingerprint(refs[1]["traces"])
        and len({z["kernel"]["commit"] for z in d["build"].values()}) == 1
        and w.positive(d["peak"])
        and d["width"] == w.N
        and d["limit"] == w.LIMIT
        and d["group"] == w.queue.GROUP
        and d["panels"] == w.queue.PANELS
        and list(d["arms"]) == list(ORDER),
        "Wrong inputs or setup",
    )
    rows = prior["runs"][0]["serial"][: w.N]
    out = {}
    for tag in ORDER:
        arm = d["arms"][tag]
        vector = tag == "both"
        w.arm(arm, w.settings("p8-wide"), vector=vector, tiles=vector)
        ab.validate_gather(arm["gather_grid"], vector)
        ab.modes("vector" if vector else "scalar", arm["steps"])
        w.proof(rows, arm["proof"])
        w.timing(rows, arm["instrumented"])
        out[tag] = summary(arm["windows"], vector)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    ab.options(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "result.json"), ab.inputs(a), a.git)
    file = a.folder / "summary.json"
    if a.write:
        file.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(file) == result, "Changed node attribution")
    for k, row in result.items():
        print(k, row["kernel_ms_per_step"], row["kernels"][:8])


if __name__ == "__main__":
    main()
