"""Draw the BF16 prefill medians and the complete Korean generations."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "gb10-01" / "hf-prefill" / "summary.json"
CHART = HERE / "hf-prefill.svg"
ARMS = {"default": "#526579", "fused": "#2464ac", "staged": "#007565"}


def render(d):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 910 600" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen4-35B-A3B · GB10 · BF16</title>',
        '<desc id="desc">Input tokens per second to first token, then total time to generate six answers. Lines mark the range of four prompt measurements. All bars begin at zero.</desc>',
        '<rect width="910" height="600" rx="14" fill="#f4f7fa"/>',
        '<g font-family="DejaVu Sans, sans-serif" font-size="16" fill="#172c40">',
    ]

    def label(x, y, value, size=16, weight=400):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{value}</text>'
        )

    def bar(y, arm, width):
        if not 0 < width < 555:
            raise ValueError("Review chart limits")
        label(38, y + 5, arm, 16, 700 if arm == "staged" else 400)
        out.append(
            f'<rect x="149" y="{y - 9}" width="{width:.2f}" height="18" rx="3" fill="{ARMS[arm]}"/>'
        )

    label(32, 36, "Qwen4-35B-A3B    /    GB10    /    BF16", 22, 700)
    label(
        32,
        67,
        "Input tokens/s to first token   ·   median and range of 4 calls   ·   higher is better",
        17,
    )
    for i, k in enumerate(("cut", "pp1", "32768-table")):
        case = d["cases"][k]
        n = case["length"]
        top = 101 + i * 117
        label(32, top, f"{n:,} input tokens", 17, 700)
        for j, arm in enumerate(ARMS):
            p = case["arms"][arm]
            y = top + 24 + j * 26
            bar(y, arm, p["input_tps"] / 10)
            lo = 149 + n * 100 / p["max_ms"]
            hi = 149 + n * 100 / p["min_ms"]
            out.append(
                f'<path d="M{lo:.2f} {y}H{hi:.2f}M{lo:.2f} {y - 6}v12M{hi:.2f} {y - 6}v12" stroke="#101920" stroke-width="2.5"/>'
            )
            label(715, y + 5, f"{p['input_tps']:,.0f}", 17, 700)
            label(792, y + 5, f"{p['median_ms'] / 1000:.3f} s")
    out.append('<path d="M32 432H877" stroke="#b8c8d8"/>')
    label(
        32,
        463,
        "6 complete answers   ·   2,560 output tokens   ·   mean seconds   ·   lower is better",
        17,
        700,
    )
    for j, arm in enumerate(ARMS):
        y = 495 + j * 34
        item = d["suite"][arm]
        t = item["total_s"]
        bar(y, arm, 15 * t)
        label(715, y + 5, f"{t:.3f} s", 17, 700)
    return "\n".join(out + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    svg = render(json.loads(SOURCE.read_bytes())).encode()
    if parser.parse_args().write:
        CHART.write_bytes(svg)
    if svg != CHART.read_bytes():
        raise SystemExit("Stale hf-prefill.svg")
    print("BF16 prefill plot matches the prompt and answer times.")
