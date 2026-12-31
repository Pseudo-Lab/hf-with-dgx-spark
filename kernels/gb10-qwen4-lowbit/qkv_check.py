"""Verify QKV layout, inputs, outputs, prior measurements and paired times."""

import argparse
import csv
import io
from itertools import permutations
from pathlib import Path
from statistics import median

import evidence as ev
import lane_check as grid
import retrieval_check

OUT = ev.OUT.parent / "qkv"
PATHS = ("prior", "rust")
TRIO = ("prior", "pairs", "rust")
ORDERS = tuple(permutations(TRIO))
PAIR_REV = "30565953d71605f941e84c28e8673cf925dba12e"
PAIR_PATH = "kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/device.ptx"
PAIR_PTX = "ed8c02441f403ab1d4f5d440a4cf623304abf473d7999027954bc1785b403fec"
VECTOR = [10, 12, 14, 16]
TUNED = [[1, 4], [2, 4], [4, 4], [6, 2], [8, 4], [10, 4], [12, 4], [14, 4], [16, 4]]
SOURCES = grid.SOURCES | {"qkv_bench.py", "qkv_check.py", "retrieval_check.py"}
WARPS = [[1, 4], [2, 4], [4, 4], [6, 2], [8, 4], [10, 2], [12, 2], [16, 2]]


def report(data, reference, *, git):
    retrieval_check.provenance(data, reference, SOURCES, git, builds=(ev.HERE,))
    three = "pair_ptx" in data
    paths = TRIO if three else PATHS
    schedule = TUNED if three else WARPS
    if three:
        ev.check(
            data["pair_ptx"] == PAIR_PTX
            and data["order"] == [list(row) for row in ORDERS]
            and grid.ROUNDS % len(ORDERS) == 0
            and data["vector_widths"] == VECTOR
            and data["storage"]["pairs"] == data["storage"]["rust"],
            "Mismatched QKV control or measurement order",
        )
        if git:
            ev.check(
                retrieval_check.summarize.historical(PAIR_REV, ev.ROOT / PAIR_PATH)
                == PAIR_PTX,
                "Mismatched baseline PTX",
            )
    else:
        ev.check(
            not {"order", "vector_widths"} & data.keys(),
            "Missing QKV baseline",
        )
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
        and data["warps"] == schedule
        and set(data["storage"]) == set(paths)
        and data["source"] == base["source"]
        and data["restored"] == dict.fromkeys(paths, base["restored"])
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
        + (
            ["pair_us", "pair_over_rust", "pair_min", "pair_max", "pair_wins"]
            if three
            else []
        )
    )
    for case, old, d in zip(data["cases"], base["cases"], grid.WIDTHS, strict=True):
        ev.check(
            case["width"] == d
            and case["input"] == old["input"]
            and case["control"] == old["control"]
            and set(case["runs"]) == set(paths),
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
        extra_row = []
        if three:
            c = case["runs"]["pairs"]["ms"]
            rel = [u / v for u, v in zip(c, b, strict=True)]
            extra_row = [
                round(scale * median(c), 4),
                round(median(rel), 5),
                round(min(rel), 5),
                round(max(rel), 5),
                sum(v > 1 for v in rel),
            ]
        writer.writerow(
            [
                d,
                next(w for w, _ in schedule if w >= d),
                n * 8192 * d,
                round(scale * median(a), 4),
                round(scale * median(b), 4),
                round(median(ratios), 5),
                round(min(ratios), 5),
                round(max(ratios), 5),
                sum(v > 1 for v in ratios),
            ]
            + extra_row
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
