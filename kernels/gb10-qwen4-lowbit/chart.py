"""Static GitHub-readable comparison of throughput and two different quality checks."""

from html import escape
from math import ceil

import evidence as ev


def render(stats):
    # SVG text and rectangles only. Keep the numbers legible in a GitHub preview.
    width, row = 1120, 56
    height = 229 + len(stats) * row
    navy, gray, exact, other = "#142c42", "#455e71", "#056b60", "#af4e1b"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title about">',
        '<title id="title">Qwen4-35B-A3B · GB10에서 측정한 디코딩 속도와 품질</title>',
        '<desc id="about">입력 847토큰, 출력 128토큰. 원본 비트가 일치하는 경로와 다른 가중치를 쓰는 경로를 구분했다. 값은 옆의 CSV 파일에서도 확인할 수 있다.</desc>',
        '<g font-family="DejaVu Sans, Noto Sans CJK KR, Apple SD Gothic Neo, sans-serif" font-size="18">',
    ]

    def rect(x, y, w, h, color):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{color}"/>'
        )

    def text(x, y, s, color=navy, size=18, anchor="start", weight=400):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(str(s))}</text>'
        )

    def speed(name):
        return stats[name]["timing"]["code"]["128"]["decode_tok_s"]["median"]

    rect(0, 0, width, height, "#fcfdff")
    text(31, 43, "Qwen4-35B-A3B   /   NVIDIA GB10", size=28, weight=700)
    text(
        31,
        76,
        "입력 847토큰  ·  생성 128토큰  ·  단일 요청  ·  예열 후 3회 중앙값",
        gray,
    )
    for x, title in [
        (31, "모델 경로"),
        (266, "디코딩 (토큰/초)"),
        (753, "비트/가중치"),
        (901, "PPL ↓"),
        (1085, "첫 토큰 정답"),
    ]:
        text(x, 116, title, gray, 17, "end" if x > 600 else "start", 600)
    rect(30, 129, 1060, 1, "#c6d4dd")
    cap = ceil(max(map(speed, stats)) / 10) * 10
    names = [n for n in ev.EXACT if n in stats]
    names.extend(sorted((n for n in stats if n not in names), key=speed))
    for i, name in enumerate(names):
        y = 133 + row * i
        v = stats[name]
        color = exact if name in ev.EXACT else other
        if i % 2:
            rect(22, y, 1076, row, "#f0f4f7")
        text(31, y + 34, name, navy, 18, weight=600)
        rect(266, y + 18, 302, 20, "#e2eaf0")
        rect(266, y + 18, round(302 * speed(name) / cap, 2), 20, color)
        text(634, y + 34, f"{speed(name):.2f}", color, 19, "end", 700)
        text(753, y + 34, f"{v['model_bpw']:.3f}", navy, 18, "end")
        text(901, y + 34, f"{v['wiki']['ppl']:.3f}", navy, 18, "end")
        text(1085, y + 34, f"{v['quality']['kmmlu']['correct']} / 250", navy, 18, "end")
    for x, color, title in [
        (31, exact, "원본 BF16 동등성 확인"),
        (360, other, "변환 가중치 복원 기준"),
    ]:
        rect(x, height - 72, 18, 18, color)
        text(x + 28, height - 56, title, color, 17, weight=600)
    text(
        31,
        height - 23,
        "PPL은 WikiText-2 전체 테스트, 첫 토큰은 한국어 KMMLU 5개 과목이다. 두 지표는 서로 다른 품질을 측정한다.",
        gray,
        16,
    )
    return "\n".join([*parts, "</g>", "</svg>", ""])
