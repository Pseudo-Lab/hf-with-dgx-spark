"""Plot per-kernel and full-model gains separately. Only stored times are used."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE / "qsa-tiles.svg"
DATA = HERE / "gb10-01"


def render(layers, models):
    rows = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 645" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen4 on GB10 · Same inputs, two different timing scopes</title>',
        '<desc id="desc">First panel compares two attention kernels with grouped attention on ten W3 prompts. Second panel compares four full-model runs at each precision. Positive gains mean faster processing.</desc>',
        '<rect width="960" height="645" rx="16" fill="#f6f8fb"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]
    navy = "#193148"
    muted = "#486174"
    teal = "#006d65"
    blue = "#2459ac"

    def label(x, y, s, n=15, c=navy, bold=False, align="start"):
        weight = 700 if bold else 400
        rows.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{n}" fill="{c}" font-weight="{weight}">{s}</text>'
        )

    def dot(x, y, color, selected=False):
        if selected:
            rows.append(
                f'<circle cx="{x:.1f}" cy="{y}" r="8" fill="none" stroke="{color}" stroke-width="1.4"/>'
            )
        rows.append(f'<circle cx="{x:.1f}" cy="{y}" r="5" fill="{color}"/>')

    label(26, 35, "GB10    /    Qwen4-35B-A3B", 17, muted, True)
    label(26, 68, "W3 sparse attention   ·   10 layers per prompt", 23, navy, True)
    label(
        26,
        95,
        "Throughput relative to grouped attention. The ring marks the fixed automatic choice.",
        16,
        muted,
    )
    for x, k in ((29, "Input tokens"), (741, "Bands"), (834, "Pairs")):
        label(
            x,
            126,
            k,
            15,
            teal if k == "Bands" else blue if k == "Pairs" else muted,
            True,
        )
    x0 = 489
    scale = 15
    for tick in (-15, -10, -5, 0, 5, 10):
        x = x0 + tick * scale
        rows.append(
            f'<path d="M{x} 134v277" stroke="{muted if tick == 0 else "#c9d4df"}"/>'
        )
        label(x, 126, (f"{tick:+d}%" if tick else "0%"), 14, muted, False, "middle")
    for i, (key, r) in enumerate(
        sorted(layers.items(), key=lambda pair: pair[1]["tokens"])
    ):
        y = 149 + 27 * i
        s = f"{r['tokens']:,}"
        if key.startswith("repeat"):
            s += "   repeat"
        elif key == "32768-table":
            s += "   table"
        label(28, y + 5, s)
        ms = r["ms"]
        for name, c, col, shift in (
            ("attend_bands", teal, 808, -4),
            ("attend_pairs", blue, 902, 4),
        ):
            gain = 100 * (ms["attend_grouped"] / ms[name] - 1)
            selected = r["selected"] == name
            dot(x0 + gain * scale, y + shift, c, selected)
            label(col, y + 5, f"{gain:+.1f}%", 15, c, selected, "end")

    rows.append('<path d="M26 423H934" stroke="#adbfcd"/>')
    label(
        26, 458, "Full model   ·   relative to the optimized baseline", 22, navy, True
    )
    label(
        26,
        484,
        "Input to first token (81,660 tokens) and six complete answers (2,560 generated tokens).",
        16,
        muted,
    )
    for x, title in (
        (28, "Enabled"),
        (418, "BF16 input"),
        (572, "W3 input"),
        (735, "BF16 answer"),
        (902, "W3 answer"),
    ):
        label(x, 518, title, 16, muted, True, "start" if x == 28 else "end")
    for i, (k, title) in enumerate(
        (
            ("tiles", "Auto tiles"),
            ("head_order", "DeltaNet scan"),
            ("both", "Auto tiles + scan"),
        )
    ):
        y = 552 + i * 32
        label(28, y, title, 17, navy, i == 2)
        for x, mode, metric in (
            (418, "bf16", "input_tps"),
            (572, "w3-shared", "input_tps"),
            (735, "bf16", "end_to_end_tps"),
            (902, "w3-shared", "end_to_end_tps"),
        ):
            s = models[mode]["suite"]
            gain = 100 * (s[k][metric] / s["base"][metric] - 1)
            label(
                x,
                y,
                f"{gain:+.2f}%",
                17,
                teal if gain >= 0 else "#934226",
                i == 2,
                "end",
            )
    return "\n".join(rows + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    chart = render(
        *(
            json.loads((DATA / name / "summary.json").read_text())
            for name in ("hf-qsa-tiles", "hf-tiles")
        )
    ).encode()
    if args.write:
        TARGET.write_bytes(chart)
    if TARGET.read_bytes() != chart:
        raise SystemExit("Stale qsa-tiles.svg")
