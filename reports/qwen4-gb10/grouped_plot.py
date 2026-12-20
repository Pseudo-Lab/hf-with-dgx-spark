"""Generate the grouped QSA comparison from the published timing summary."""

import argparse
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
CHART = HERE / "grouped-query.svg"
SOURCE = HERE / "gb10-01" / "hf-grouped" / "summary.json"
ARMS = [
    ("sparse", "A   Prior", "#506478"),
    ("grouped", "B   QSA", "#245ca8"),
    ("combined", "C   All 3", "#007565"),
]


def render(d):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 624" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen4-35B-A3B on GB10 · Time to first token and six complete responses</title>',
        '<desc id="desc">Times for the previous optimized model, grouped attention alone and all three kernel changes, compared within each precision. Each row starts at zero. Lines mark observed ranges.</desc>',
        '<rect width="960" height="624" rx="14" fill="#f5f8fa"/>',
        '<g font-family="DejaVu Sans, sans-serif" font-size="16" fill="#162c40">',
    ]

    def label(x, y, value, size=16, weight=400):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{value}</text>'
        )

    label(30, 38, "Qwen4-35B-A3B   /   GB10", 24, 700)
    label(462, 37, "Seconds   ·   shorter is better   ·   lines show range", 17)
    label(139, 82, "BF16", 20, 700)
    label(540, 82, "W3   /   ring-mid", 20, 700)
    for name, top, title, scale in (
        ("cut", 103, "8,154 input tokens   /   to first token", 2),
        ("32768-table", 271, "32,257 input tokens   /   to first token", 9),
        (
            None,
            439,
            "6 answers   /   2,560 output tokens including prompt processing",
            30,
        ),
    ):
        out.append(f'<path d="M30 {top}H930" stroke="#b8c8d8"/>')
        label(30, top + 26, title, 17, 700)
        label(789, top + 26, f"Axis   0 to {scale} s", 15)
        for j, (arm, tag, color) in enumerate(ARMS):
            y = top + 56 + j * 38
            label(30, y + 6, tag, 16, 700)
            for mode, x in (("bf16", 139), ("w3-shared", 540)):
                if name is None:
                    a = d[mode]["suite"][arm]
                    elapsed = mean(a["complete_s"])
                    lo = min(a["complete_s"])
                    hi = max(a["complete_s"])
                else:
                    a = d[mode]["cases"][name][arm]
                    elapsed = a["median_ms"] / 1000
                    lo, hi = a["min_ms"] / 1000, a["max_ms"] / 1000
                if not 0 < lo <= elapsed <= hi <= scale:
                    raise ValueError(f"Invalid range for {mode} {name} {arm}")
                unit = 275 / scale
                left, right = x + unit * lo, x + unit * hi
                out.append(
                    f'<rect x="{x}" y="{y - 10}" width="{elapsed * unit:.2f}" height="20" fill="{color}" rx="3"/>'
                )
                out.append(
                    f'<path d="M{left:.2f} {y}H{right:.2f}M{left:.2f} {y - 8}v16M{right:.2f} {y - 8}v16" stroke="#131c24" stroke-width="2"/>'
                )
                label(x + 285, y + 6, f"{elapsed:.3f} s", 17, 700)
    return "\n".join(out + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    svg = render(json.loads(SOURCE.read_bytes())).encode()
    if parser.parse_args().write:
        CHART.write_bytes(svg)
    if CHART.read_bytes() != svg:
        raise SystemExit("Stale grouped-query.svg")
    print("Grouped QSA chart matches both precisions.")
