"""Verify QKV layout, inputs, outputs, prior measurements and paired times."""

import argparse
import csv
import io
from pathlib import Path
from statistics import median

import evidence as ev
import lane_check as grid
import retrieval_check

OUT = ev.OUT.parent / "qkv"
PATHS = ("prior", "rust")
SOURCES = grid.SOURCES | {"qkv_bench.py", "qkv_check.py", "retrieval_check.py"}
WARPS = [[1, 4], [2, 4], [4, 4], [6, 2], [8, 4], [10, 2], [12, 2], [16, 2]]


def report(data, reference, *, git):
    retrieval_check.provenance(data, reference, SOURCES, git, builds=(ev.HERE,))
    base = ev.read(grid.OUT / "rows.json")["groups"][0]
    n = len(grid.LAYERS)
    count = n * 8192 * 2048
    extra = data["storage"]["rust"] - count * 23 // 16
    ev.check(
        base["name"] == "in_proj_qkv"
        and base["bits"] == 12
        and data["layers"] == list(grid.LAYERS)
        and data["rounds"] == grid.ROUNDS
        and data["repeats"] == grid.REPEATS
        and data["warps"] == WARPS
        and data["source"] == base["source"]
        and data["restored"] == dict.fromkeys(PATHS, base["restored"])
        and data["storage"]["prior"] == base["bytes"]
        and type(extra) is int
        and extra % 64 == 0
        and 0 <= extra <= count,
        "Mismatched QKV storage, schedule or projection source",
    )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "positions",
            "width",
            "elements",
            "prior_us",
            "rust_us",
            "paired_median",
            "min",
            "max",
            "wins",
        ]
    )
    for case, old, d in zip(data["cases"], base["cases"], grid.WIDTHS, strict=True):
        ev.check(
            case["width"] == d
            and case["input"] == old["input"]
            and case["control"] == old["control"]
            and set(case["runs"]) == set(PATHS),
            "Mismatched QKV input or baseline bits",
        )
        for side in case["runs"].values():
            ev.check(
                side["output"] == old["control"]
                and len(side["ms"]) == grid.ROUNDS
                and all(ev.finite(t) and t > 0 for t in side["ms"]),
                "QKV output changed or invalid timing",
            )
        a, b = [case["runs"][key]["ms"] for key in PATHS]
        scale = 1000 / (grid.REPEATS * n)
        ratios = [u / v for u, v in zip(a, b, strict=True)]
        writer.writerow(
            [
                d,
                next(w for w, _ in WARPS if w >= d),
                n * 8192 * d,
                round(scale * median(a), 4),
                round(scale * median(b), 4),
                round(median(ratios), 5),
                round(min(ratios), 5),
                round(max(ratios), 5),
                sum(v > 1 for v in ratios),
            ]
        )
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    args = p.parse_args()
    csv_path = args.folder / "summary.csv"
    result = report(
        ev.read(args.folder / "qkv.json"),
        ev.read(args.records / "reference.json"),
        git=args.git,
    )
    if args.write:
        csv_path.write_text(result)
    ev.check(csv_path.read_text() == result, "Rebuild QKV summary")
    print(result, end="")
