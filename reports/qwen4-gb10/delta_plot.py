"""Draw paired prefill savings and show the spread across prompt and process."""

import argparse
import json
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent
FOLDER = BASE / "gb10-01" / "hf-delta-graphs"
OUT = BASE / "delta-replay.svg"
MODES = {"bf16": ("3-staged", "4-staged"), "w3-shared": ("0-w3", "7-w3")}
PROMPTS = (
    "prefix256",
    "prefix257",
    "prefix512",
    "prefix1024",
    "4096-table",
    "4096-explain",
    "prefix2048",
)
NAMES = ("256", "257", "512", "1,024", "2,045 표", "2,045 설명", "2,048")


def read(folder):
    def get(name):
        return json.loads((folder / (name + ".json")).read_bytes())

    summary = get("summary")
    result = {}
    for mode, files in MODES.items():
        raw = [get(f) for f in files]
        view = result[mode] = {}
        for key in PROMPTS:
            cell = summary[mode]["prompts"][key]
            values = {}
            for p in ("direct", "separate", "fused"):
                values[p] = []
                for r in raw:
                    for side in "ab":
                        times = [
                            x["ns"]
                            for x in r["calls"]
                            if x["key"] == key
                            and x["policy"] == p
                            and x["side"] == side
                        ]
                        if len(times) != 6:
                            raise ValueError("Incomplete subset")
                        values[p].append(median(times) * 1e-6)
            savings = [
                a - b for a, b in zip(values["direct"], values["fused"], strict=True)
            ]
            cold = max(cell["fused"]["prepare_ns"]) * 1e-6
            view[key] = {
                "before": 100
                * (1 - 1 / cell["direct_over_fused"] * cell["separate_over_fused"]),
                "after": 100 * (1 - 1 / cell["direct_over_fused"]),
                "saved": savings,
                "low": min(savings),
                "high": max(savings),
                "points": [
                    100 * s / t for s, t in zip(savings, values["direct"], strict=True)
                ],
                "wins": sum(s > 0 for s in savings),
                "fused_wins": sum(
                    x < y
                    for x, y in zip(values["fused"], values["separate"], strict=True)
                ),
                "slow_recovery": None
                if min(savings) <= 0
                else 1 + int(cold / min(savings)),
            }
    return result


def render(data):
    navy = "#152e49"
    grey = "#4b627b"
    teal = "#057565"
    clay = "#a84320"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="514" viewBox="0 0 1080 514" role="img" aria-labelledby="t d">',
        '<title id="t">GB10에서 Qwen4의 DeltaNet 입력 준비 단계를 결합한 효과</title>',
        '<desc id="d">입력 길이별로 첫 토큰까지의 시간을 직접 실행과 비교했다. 빈 네모는 연산을 나누어 캡처한 그래프, 채운 원은 결합한 그래프다. 얇은 선은 두 입력과 두 프로세스에서 얻은 결합 그래프의 절약률 네 개의 범위다.</desc>',
        '<rect width="1080" height="514" rx="15" fill="#f7f9fd"/>',
        '<g font-family="DejaVu Sans, Noto Sans CJK KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif">',
    ]

    def text(x, y, t, size=15, weight=400, color=navy, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" font-weight="{weight}" fill="{color}">{t}</text>'
        )

    def line(x, y, z, w, c, h):
        out.append(
            f'<path d="M{x:.1f} {y}L{z:.1f} {w}" stroke="{c}" fill="none" stroke-width="{h}"/>'
        )

    def square(x, y):
        out.append(
            f'<rect x="{x - 5:.1f}" y="{y - 5}" width="10" height="10" stroke="{clay}" fill="white" stroke-width="2.5"/>'
        )

    def circle(x, y):
        out.append(
            f'<circle cx="{x:.1f}" cy="{y}" r="6.2" fill="{teal}" stroke="white" stroke-width="1.2"/>'
        )

    text(28, 40, "DeltaNet 준비 연산을 그래프 안에서 결합했을 때", 26, 700)
    text(
        28,
        71,
        "첫 토큰까지 걸린 시간의 절약률  ·  직접 실행 = 0%   /   오른쪽일수록 빠름",
        16,
        400,
        grey,
    )
    square(699, 65)
    text(714, 71, "분리", 16, 600, clay)
    circle(779, 65)
    text(793, 71, "결합", 16, 600, teal)
    line(862, 65, 890, 65, teal, 2)
    text(900, 71, "결합의 반복 범위", 16, 500, grey)
    for i, (mode, heading) in enumerate(zip(MODES, ("BF16", "W3"), strict=True)):
        x = 24 + i * 526

        def pos(v, x=x):
            if not -36 < v < 36:
                raise ValueError("Adjust the axis")
            return x + 262 + 4.75 * v

        out.append(
            f'<rect x="{x}" y="94" width="506" height="365" rx="10" fill="white"/>'
        )
        text(x + 16, 127, heading, 21, 700)
        text(x + 490, 127, "결합", 15, 700, teal, "end")
        for j in range(-30, 31, 10):
            axis = pos(j)
            line(
                axis,
                140,
                axis,
                442,
                "#7c8da2" if j == 0 else "#e2e8ef",
                1.4 if j == 0 else 1,
            )
            text(
                axis,
                127,
                str(j) + "%" if j <= 0 else "+" + str(j) + "%",
                13,
                500,
                grey,
                "middle",
            )
        for j, (key, label) in enumerate(zip(PROMPTS, NAMES, strict=True)):
            y = 164 + j * 43
            d = data[mode][key]
            a, b = pos(d["before"]), pos(d["after"])
            low, high = pos(min(d["points"])), pos(max(d["points"]))
            text(x + 16, y + 6, label, 15, 500)
            line(a, y, b, y, "#abbdcb", 4)
            square(a, y)
            circle(b, y)
            line(low, y + 10, high, y + 10, teal, 1.5)
            for t in (low, high):
                line(t, y + 7, t, y + 13, teal, 1.5)
            text(x + 490, y + 6, f"{d['after']:+.1f}%", 16, 700, teal, "end")
    text(
        28,
        492,
        "입력 2종 × 실행 순서 2종의 범위를 표시했다. 원과 네모는 경로별 24회 중앙값으로 계산했다. 그래프 준비 시간은 제외했다.",
        15,
        400,
        grey,
    )
    return "\n".join(out + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    blob = render(read(FOLDER)).encode()
    if args.write:
        OUT.write_bytes(blob)
    if OUT.read_bytes() != blob:
        raise SystemExit("Regenerate delta-replay.svg")
