"""Audit exact signed PLE fitting on real shards and whole-model conversions."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import evidence as ev
import lut_check as lut
import retrieval_check

SOURCES = lut.SOURCES | {"table_fit_check.py"}
ORDER = lut.ORDER
PANEL = lut.PANEL
ROWS = 160003584
BLOCK = ROWS // 128
CHUNK = 2**18
# Exercise both the full steady-state chunks and the tail of a real file.
SLICES = ((0, 0), (17, 1), (31, 4), (61, 2), (100, 3), (127, 4))


def compare(a, b):
    return {"legacy_s": a, "rust_s": b, "speedup": a / b}


def review(data, control):
    rows = data["full"]
    ev.check(
        data["control"] == control["verified"]
        and data["order"] == ORDER
        and data["panel_order"] == PANEL
        and len(rows) == len(ORDER),
        "Changed conversion order",
    )
    for row, mode in zip(rows, ORDER, strict=True):
        lut.payload(row, mode, control)
    result = []
    count = 0
    for sample, (shard, index) in zip(data["panel"], SLICES, strict=True):
        n = min(CHUNK, BLOCK - index * CHUNK)
        values = sample["samples"]
        ev.check(
            (sample["shard"], sample["offset"], sample["rows"])
            == (shard, index * CHUNK, n)
            and len(values) == len(PANEL)
            and all(ev.finite(v) and v > 0 for v in values)
            and sample["legacy"] == sample["rust"]
            and sample["rust"].keys() == {"weight", "high", "scale"},
            "Different PLE rows, words or scales",
        )
        for digest in (sample["input"], *sample["rust"].values()):
            ev.sha(digest)
        count += n
        result.append(
            compare(
                *(
                    median(v for m, v in zip(PANEL, values, strict=True) if m == c)
                    for c in "AB"
                )
            )
        )
    return {
        "values": 128 * ROWS,
        "row_bytes": 50 * ROWS,
        "book_bytes": 256,
        "model_bytes": control["model_bytes"],
        "sample_rows": count,
        "chunks": result,
        "sum_of_medians": compare(
            *(math.fsum(p[k] for p in result) for k in ("legacy_s", "rust_s"))
        ),
        "full_mean": compare(
            *(
                math.fsum(row["seconds"] for row in rows if row["mode"] == c)
                / ORDER.count(c)
                for c in "AB"
            )
        ),
        "pairs": [
            compare(rows[0]["seconds"], rows[1]["seconds"]),
            compare(rows[3]["seconds"], rows[2]["seconds"]),
        ],
        "peak_bytes": {
            k: max(v["peak"] for v in rows if v["mode"] == c)
            for c, k in zip("AB", ("legacy", "rust"), strict=True)
        },
    }


def validate(data, ref, control, git):
    retrieval_check.provenance(data, ref, SOURCES, git, builds=(ev.HERE,))
    return review(data, control)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    ref, control = lut.controls(a.inputs, a.git)
    folder = a.inputs / "table-fit"
    report = validate(ev.read(folder / "conversion.json"), ref, control, a.git)
    dst = folder / "summary.json"
    raw = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    if a.write:
        dst.write_bytes(raw)
    ev.check(dst.read_bytes() == raw, "Stale PLE fit summary")
    print(
        "Verified", len(ORDER), "conversions of", report["values"], "embedding values"
    )
