"""Plot decoding and wall throughput under one matching H16 cache."""

import argparse
import csv
import math
from html import escape
from pathlib import Path

import evidence as ev

DEFAULT = ev.OUT.parent / "h16-mma"
NAMES = {
    "A": "Triton 기준",
    "B": "Rust 전문가",
    "C": "B + 전체 경로 최적화",
    "D": "C + 최대 7토큰 제안",
}


def rates(rows):
    values = {}
    for row in rows:
        key = row["prompt"], int(row["output_tokens"]), row["method"]
        lo, mid, hi, wall = (
            float(row[name])
            for name in ("decode_min", "decode_median", "decode_max", "wall_tok_s")
        )
        ev.check(
            int(row["samples"]) == 6
            and 0 < lo <= mid <= hi
            and 0 < wall
            and math.isfinite(max(hi, wall))
            and key not in values,
            "Invalid or duplicated H16 speed",
        )
        values[key] = (lo, mid, hi, wall)
    ev.check(
        values.keys()
        == {
            (case, n, method)
            for case in ev.CASES
            for n in (32, 128)
            for method in NAMES
        },
        "Missing H16 input or configuration",
    )
    return values


def render(values):
    limit = 20 * math.ceil(max(max(v) for v in values.values()) / 20)
    # Use the same throughput axis for all four prompts and output lengths.
    ink, muted, line = "#122d42", "#465f74", "#d6e1e7"
    green, rust = "#00665d", "#ae4911"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="694" viewBox="0 0 1080 694" role="img" aria-labelledby="title desc">',
        '<title id="title">GB10에서 같은 W3 H16 파일을 이용한 Qwen 4의 처리량</title>',
        '<desc id="desc">입력 길이 49와 847, 생성 길이 32와 128에서 4가지 방법을 비교한다. 원은 디코딩 중앙값, 선은 최솟값에서 최댓값, 네모는 첫 토큰 대기를 포함한 처리량이다.</desc>',
        '<rect width="1080" height="694" fill="#fff"/>',
        '<g font-family="Noto Sans CJK KR, Malgun Gothic, Apple SD Gothic Neo, sans-serif">',
    ]

    def label(x, y, t, size=16, color=ink, w=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{w}">{escape(str(t))}</text>'
        )

    def dot(x, y):
        parts.append(f'<circle cx="{x:.2f}" cy="{y}" r="6" fill="{green}"/>')

    def box(x, y):
        parts.append(
            f'<rect x="{x - 5:.2f}" y="{y - 5}" width="10" height="10" fill="{rust}"/>'
        )

    def bar(x1, x2, y):
        parts.append(
            f'<path d="M{x1:.2f} {y}H{x2:.2f}" stroke="{green}" stroke-width="3" stroke-linecap="round"/>'
        )

    label(30, 43, "같은 W3 H16 가중치로 실행한 네 가지 경로", 27, ink, 700)
    label(1052, 41, "Qwen4-35B-A3B   /   NVIDIA GB10", 16, muted, 600, "end")
    bar(32, 56, 77)
    dot(44, 77)
    label(68, 83, "디코딩 중앙값과 범위", 16, green, 600)
    box(288, 77)
    label(304, 83, "첫 토큰 포함 처리량", 16, rust, 600)
    label(1052, 83, "단위  토큰/초", 16, muted, 500, "end")

    for i, (prompt, title) in enumerate(
        (("short", "한국어 질문 49토큰"), ("code", "코드 설명 847토큰"))
    ):
        y = 108 + i * 247
        parts.append(
            f'<rect x="28" y="{y}" width="1024" height="38" rx="4" fill="#eff4f8"/>'
        )
        label(42, y + 26, title, 18, ink, 700)
        for j, n in enumerate((32, 128)):
            x0 = 247 + j * 408
            span = 255
            label(x0, y + 25, f"{n}토큰 생성", 17, ink, 700)
            for tick in range(5):
                x = x0 + span * tick / 4
                label(
                    round(x, 2), y + 61, int(tick * limit / 4), 13, muted, 500, "middle"
                )
                parts.append(f'<path d="M{x:.2f} {y + 68}v161" stroke="{line}"/>')
            for offset, color, key in ((323, green, "디코딩"), (389, rust, "전체")):
                label(x0 + offset, y + 61, key, 14, color, 600, "end")
            for r, (key, name) in enumerate(NAMES.items()):
                row = y + 86 + r * 42
                if not j:
                    label(41, row + 7, key, 16, muted, 700)
                    label(68, row + 7, name, 16, ink, 600)
                lo, mid, hi, wall = values[prompt, n, key]
                bar(x0 + span * lo / limit, x0 + span * hi / limit, row - 6)
                dot(x0 + span * mid / limit, row - 6)
                box(x0 + span * wall / limit, row + 7)
                label(x0 + 323, row + 7, f"{mid:.2f}", 16, green, 700, "end")
                label(x0 + 389, row + 7, f"{wall:.2f}", 16, rust, 600, "end")
    parts.append(f'<path d="M28 606H1052" stroke="{line}"/>')
    label(
        30,
        638,
        "각 조건 6회   ·   정순과 역순으로 3회씩 측정   ·   배치 1   ·   모델 준비와 그래프 캡처 시간 제외",
        16,
        muted,
    )
    label(
        30,
        668,
        "전체 처리량은 생성한 토큰 수를 여섯 요청의 총시간으로 나눈 값입니다. 두 입력의 토큰과 캐시를 따로 검증했습니다.",
        16,
        muted,
    )
    return "\n".join([*parts, "</g>", "</svg>", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=DEFAULT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    with (a.folder / "summary.csv").open(newline="", encoding="utf-8") as f:
        expected = render(rates(csv.DictReader(f))).encode()
    path = a.folder / "rates.svg"
    if a.write:
        path.write_bytes(expected)
    ev.check(path.read_bytes() == expected, "Stale H16 speed chart")
    print("Verified chart for 16 H16 conditions")


if __name__ == "__main__":
    main()
