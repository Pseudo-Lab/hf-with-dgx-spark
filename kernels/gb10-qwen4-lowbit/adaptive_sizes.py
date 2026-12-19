"""Audit both size denominators for the adaptive and nested expert tables."""

import argparse
from pathlib import Path

import budgets
import evidence as ev
import footprint
import lane_model_check as lanes
import nested_check as nested

START = "<!-- adaptive-sizes start -->"
END = "<!-- adaptive-sizes end -->"


def table(root):
    ev.check(
        footprint.TEXT + footprint.VISION == budgets.PARAMETERS, "Wrong parameter split"
    )
    samples = {}
    modes = [
        ("공유 2비트", "p2"),
        ("적응형 2.5비트", "packed2"),
        ("공유 3비트", "p3"),
        ("적응형 3.5비트", "packed3"),
        ("4비트 및 넓은 대조군", "p4"),
    ]
    for key, size in [
        ("nested/summary.json", nested.size),
        ("lane-model/summary2.json", lanes.size),
        ("lane-model/summary3.json", lanes.size),
    ]:
        rows = ev.read(root / key)["timing"]
        for name, row in rows.items():
            n = size(name)
            ev.check(
                n == row["target_bytes"] and row["bits"] == 8 * n / budgets.PARAMETERS,
                "Stale model denominator",
            )
            mode = "p4" if name.startswith("wide") else name
            ev.check(samples.setdefault(mode, n) == n, "Mismatched control size")
    lines = [
        START,
        "| 전문가 저장 방식 | 비전 포함 바이트 | 전체 평균 비트 | 텍스트 바이트 | 텍스트 평균 비트 |",
        "|---|---:|---:|---:|---:|",
    ]
    for title, key in modes:
        n = samples[key]
        text = n - 2 * footprint.VISION
        lines.append(
            f"| {title} | {n:,} | {8 * n / budgets.PARAMETERS:.6f} | {text:,} | {8 * text / footprint.TEXT:.6f} |"
        )
    return "\n".join([*lines, END])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--report", type=Path, default=ev.OUT.parents[1] / "lane-tables.md")
    p.add_argument("--source", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.source is not None:
        footprint.source(a.source)
    body = a.report.read_text()
    ev.check(
        body.count(START) == body.count(END) == 1
        and body.index(START) < body.index(END),
        "Missing storage table",
    )
    updated = body.split(START)[0] + table(a.inputs) + body.split(END)[1]
    if a.write:
        a.report.write_text(updated)
    ev.check(
        a.report.read_text() == updated, "Recompute the text-only and full-model sizes"
    )
    print("5 widths, 2 parameter counts, 893,142,496 bytes of BF16 vision tensors")


if __name__ == "__main__":
    main()
