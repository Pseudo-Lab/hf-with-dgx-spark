"""Compare answer times within each weight format on three public inputs."""

import argparse
from html import escape
from math import isclose
from pathlib import Path
from statistics import median

import basalt_dense_check as dense
import basalt_speed_check as speed
import evidence as ev

LABELS = {"conv": "Data structures", "struct": "JSON array", "prose": "Essay"}


def duration(entry, n, runs):
    values = entry["ms"]["all"]
    rates = entry["wall_tps"]["all"]
    ev.check(
        len(values) == len(rates) == runs
        and entry["ms"]["median"] == median(values)
        and entry["wall_tps"]["median"] == median(rates)
        and all(
            0 < t < 3_600_000 and isclose(1e3 * n / t, v, rel_tol=1e-12)
            for t, v in zip(values, rates, strict=True)
        ),
        "Inconsistent end-to-end timing",
    )
    return median(values) * 1e-3


def rows(summary, proof, baseline):
    result = []
    for case in dense.CASES:
        row = proof[case]
        n = row["tokens"]
        ev.check(
            type(n) is int
            and 2 <= n <= dense.bench.LIMITS[case]
            and type(row["eos"]) is bool
            and (row["eos"] or n == dense.bench.LIMITS[case]),
            "Invalid completion length",
        )
        timing = summary["timing"]
        before = duration(timing[baseline][case], n, 1)
        after = duration(timing["periodic128"][case], n, 3)
        result.append((case, n, row["eos"], before, after))
    return result


def collect(root, git):
    fp, w3 = root / "basalt-dense", root / "basalt-speed"
    original = ev.read(fp / "reference.json")
    scalar = ev.read(w3 / "scalar.json")
    ev.check(original["fixtures"] == scalar["fixtures"], "Changed public inputs")
    native = dense.report(fp, root / "lowbit", git)
    low = speed.report(scalar, ev.read(w3 / "mtp.json"), root, git)
    ev.check(
        native == ev.read(fp / "summary.json") and low == ev.read(w3 / "summary.json"),
        "Stale timing summary",
    )
    return (
        rows(native, original["proof"], "reference"),
        rows(low, scalar["proof"], "scalar"),
    )


def chart(groups):
    ink, sub, sea, orange = "#102E43", "#456478", "#007563", "#A64418"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="842" viewBox="0 0 1180 842" role="img" aria-labelledby="title desc">',
        '<title id="title">Time to finish each answer on DGX Spark</title>',
        '<desc id="desc">Each bar compares verified decoding with the baseline for that row. BF16 and W3 produce different answers. Times include the prompt and first token.</desc>',
        '<rect width="1180" height="842" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def label(x, y, value, size=16, color=ink, bold=False, anchor="start"):
        weight = 700 if bold else 400
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def rect(x, y, w, h, color):
        out.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>'
        )

    def number(x, y, text, size=17, color=ink, bold=False):
        label(x, y, text, size, color, bold, "end")

    label(
        38, 39, "QWEN4-35B-A3B    /    DGX SPARK    /    GREEDY DECODE", 14, sea, True
    )
    label(36, 84, "How long did each answer take?", 33, ink, True)
    label(
        38,
        118,
        "Prompt through final token. Each comparison holds weights and generated IDs fixed.",
        18,
        sub,
    )
    for i, (name, baseline, samples) in enumerate(
        zip(
            ("BF16", "W3"),
            ("Transformers", "GB10, one token per step"),
            groups,
            strict=True,
        )
    ):
        top = 153 + 286 * i
        rect(26, top, 1128, 44, "#EAF1F5")
        label(39, top + 29, name, 20, ink, True)
        label(146, top + 28, f"{baseline} baseline", 16, sub)
        number(581, top + 28, "Before", 15, sub, True)
        number(705, top + 28, "MTP", 15, sea, True)
        number(864, top + 28, "MTP tokens/s", 15, sub, True)
        number(1136, top + 28, "Speedup", 15, sea, True)
        scale = max(max(a, b) / a for _, _, _, a, b in samples)
        for j, (case, n, eos, before, after) in enumerate(samples):
            y = top + 80 + j * 72
            label(40, y + 6, LABELS[case], 17, ink, True)
            number(330, y + 6, f"{n:,} tokens", 16, sub)
            label(
                350, y + 6, "EOS" if eos else "Limit", 15, sub if eos else orange, True
            )
            number(581, y + 6, f"{before:,.2f} s")
            number(705, y + 6, f"{after:,.2f} s", 17, sea, True)
            number(864, y + 6, f"{n / after:,.2f}")
            rect(898, y - 11, 133 / scale, 9, "#9BB1C1")
            rect(898, y + 2, 133 / scale * after / before, 9, sea)
            number(1136, y + 6, f"{before / after:.2f}×", 19, sea, True)
            if j < 2:
                rect(38, y + 36, 1100, 1, "#DDE6EB")
    rect(38, 708, 1100, 1, "#B1C4D3")
    label(
        39,
        742,
        "Gray is the baseline in each row. Green is the median of three runs with MTP and periodic field proposals.",
        16,
        sub,
    )
    label(
        39,
        774,
        "One run per baseline. The essay limit is 1,200 generated tokens. Loading and graph capture are excluded.",
        16,
        sub,
    )
    label(
        39,
        808,
        "BF16 and W3 outputs differ. Speedups compare decoders within the same weight format.",
        16,
        ink,
        True,
    )
    out.extend(("</g>", "</svg>", ""))
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=dense.ROOT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = collect(a.root, a.git)
    path = a.root / "basalt-dense/times.svg"
    svg = chart(data)
    if a.write:
        path.write_text(svg, encoding="utf-8")
    ev.check(path.read_text(encoding="utf-8") == svg, "Changed answer-time plot")
    for group in data:
        print([(key, round(a / b, 3)) for key, _, _, a, b in group])


if __name__ == "__main__":
    main()
