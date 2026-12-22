"""Compare direct and captured prompt times within each measured build."""

import argparse
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
TARGET = BASE / "prompt-replay.svg"
SHORT = ("prefix13", "prose", "conv", "struct", "prefix128", "prefix129", "prefix255")
LONG = (
    "prefix256",
    "prefix257",
    "prefix511",
    "prefix512",
    "prefix513",
    "prefix1023",
    "prefix1024",
    "prefix1025",
    "prefix2048",
    "4096-table",
    "4096-explain",
)
NAMES = {
    "conv": "38  대화",
    "prose": "19  산문",
    "struct": "98  JSON",
    "4096-table": "2,045  표",
    "4096-explain": "2,045  설명",
}


def label(key):
    if key in NAMES:
        return NAMES[key]
    return f"{int(key.removeprefix('prefix')):,}"


def render(short, long):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 804" width="1080" height="804" role="img" aria-labelledby="title desc">',
        '<title id="title">GB10에서 Qwen4의 입력 길이와 CUDA 그래프 재생 효과</title>',
        '<desc id="desc">첫 토큰까지의 시간을 직접 실행과 비교했다. 오른쪽은 시간 절약, 왼쪽은 지연을 나타낸다. 두 원은 프로세스별 결과, 막대는 두 프로세스에서 모은 중앙값으로 구한 변화율이다. 표에는 같은 길이로 몇 번 실행해야 준비 비용을 회수하는지 표시한다.</desc>',
        '<rect width="1080" height="804" rx="14" fill="#f7f9fd"/>',
        '<g font-family="DejaVu Sans, Noto Sans CJK KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif">',
    ]
    navy = "#152e49"
    grey = "#4b627b"
    green = "#057565"
    orange = "#b53c1e"

    def text(x, y, value, size=15, color=navy, weight=400, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{value}</text>'
        )

    def line(x, y, x2, y2, color, width=1):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
        )

    text(27, 34, "GB10    /    Qwen4-35B-A3B    /    CUDA Graph", 16, grey, 700)
    text(26, 72, "그래프를 재생하면 첫 토큰까지 얼마나 빨라질까?", 28, navy, 700)
    text(26, 103, "직접 실행 대비 시간 절약률", 16, grey)
    for x, color, title in [(353, orange, "느려짐"), (478, green, "빨라짐")]:
        line(x, 97, x + 22, 97, color, 7)
        text(x + 31, 103, title, 15, color, 700)
    svg.append(
        f'<circle cx="635" cy="97" r="4" fill="white" stroke="{navy}" stroke-width="2"/>'
    )
    text(650, 103, "두 프로세스 각각의 결과", 15, grey)
    text(27, 146, "입력 토큰", 16, grey, 700)
    for idx, title in enumerate(("BF16", "W3")):
        center = 291 + idx * 468
        text(center, 142, title, 20, navy, 700, "middle")
        text(center + 208, 146, "절약률", 15, grey, 700, "end")
        text(center + 280, 146, "회수", 15, grey, 700, "end")
        for mark in (-40, -20, 0, 20, 40):
            x = center + mark * 3.45
            text(x, 171, (f"{mark:+}%" if mark else "0"), 13, grey, 400, "middle")
            line(
                x,
                182,
                x,
                700,
                "#93a6ba" if not mark else "#dce4ee",
                1.5 if not mark else 1,
            )
    line(594, 124, 594, 700, "#cbd6e1")
    line(24, 182, 1056, 182, "#a9bbc9")
    line(24, 378, 1056, 378, "#a9bbc9")
    for i, key in enumerate(SHORT + LONG):
        y = 197 + 28 * i + (9 if i >= len(SHORT) else 0)
        text(27, y + 5, label(key), 15, navy, 600)
        source = short if key in SHORT else long
        for j, mode in enumerate(("bf16", "w3-shared")):
            center = 291 + j * 468
            row = source[mode]["cases"][key]
            gain = 100 * (1 - row["graph_ns"] / row["direct_ns"])
            color = green if gain > 0 else orange
            line(center, y, f"{center + gain * 3.45:.2f}", y, color, 9)
            for off, d, g in zip(
                (-2, 2),
                row["direct_by_worker_ns"],
                row["graph_by_worker_ns"],
                strict=True,
            ):
                pct = 100 * (1 - g / d)
                if abs(pct) > 40 or abs(gain) > 40:
                    raise ValueError("Extend the time axis")
                x = center + pct * 3.45
                svg.append(
                    f'<circle cx="{x:.2f}" cy="{y + off}" r="3.2" fill="white" stroke="{navy}" stroke-width="1.3"/>'
                )
            text(center + 208, y + 5, f"{gain:+.1f}%", 15, color, 700, "end")
            text(center + 280, y + 5, str(row["payback"] or "—"), 15, navy, 600, "end")
    line(24, 700, 1056, 700, "#a9bbc9")
    text(
        27,
        727,
        "경로마다 32회 측정한 시간의 중앙값을 썼다. 절약률은 (직접 실행 시간 − 재생 시간) ÷ 직접 실행 시간이다.",
        15,
        grey,
    )
    text(
        27,
        754,
        "회수는 같은 길이의 요청으로 준비 시간을 상쇄하는 데 필요한 건수다. 회수가 불가능하면 줄표를 썼다.",
        15,
        grey,
    )
    text(
        27,
        781,
        "13~255토큰과 256~2,048토큰은 별도 빌드에서 측정했다. 같은 행 안에서 직접 실행과 재생을 비교한다.",
        15,
        grey,
    )
    svg += ["</g>", "</svg>"]
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = render(
        *(
            json.loads((BASE / "gb10-01" / k / "summary.json").read_bytes())
            for k in ("hf-route-graphs", "hf-mixer-graphs")
        )
    ).encode()
    if args.write:
        TARGET.write_bytes(result)
    if TARGET.read_bytes() != result:
        raise SystemExit("Stale prompt-replay.svg")
