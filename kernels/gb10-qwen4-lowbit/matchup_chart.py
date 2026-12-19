"""Render the public 24-request comparison as an accessible, static SVG."""

from html import escape
from math import ceil

COLORS = {
    "original": ("#006b60", "원본과 검증한 경로"),
    "weight-only": ("#2858ab", "KREW 저비트"),
    "external": ("#8c4920", "외부 구현"),
}
INK = "#142f42"
MUTED = "#476176"
WIDTH = 1220
LEFT = 372
SPAN = 435
STEP = 46


def label(name):
    return (
        name.replace("KREW/lossless-plus/", "KREW 무손실 · ")
        .replace("KREW/", "KREW ")
        .replace("/", " · ")
    )


def render(rows):
    items = sorted(rows.items(), key=lambda t: (-t[1]["wall"], t[0]))
    upper = 20 * ceil(items[0][1]["wall"] / 20)
    bottom = 176 + STEP * len(items)
    h = bottom + 99
    nodes = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{h}" viewBox="0 0 {WIDTH} {h}" role="img" aria-labelledby="heading about">',
        '<title id="heading">GB10 한 대에서 측정한 Qwen4-35B-A3B의 요청 전체 처리량과 정답 수</title>',
        '<desc id="about">공개 24회에서 생성한 토큰 수를 전체 요청 시간으로 나눠 정렬했다. 오른쪽은 별도 한국어 250문항과 JSON 32문항의 정답 수다. 세부 수치는 인접한 CSV 파일에 있다.</desc>',
        '<g font-family="DejaVu Sans, Noto Sans CJK KR, Apple SD Gothic Neo, sans-serif">',
    ]

    def rect(x, y, w, height, color, r=0):
        nodes.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{height}" rx="{r}" fill="{color}"/>'
        )

    def text(x, y, body, size=18, color=INK, anchor="start", weight=400):
        nodes.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(body))}</text>'
        )

    rect(0, 0, WIDTH, h, "#fbfdff")
    text(
        28,
        44,
        "Qwen4-35B-A3B   /   GB10 한 대에서 측정한 생성 속도와 정답 수",
        28,
        weight=700,
    )
    text(28, 82, "입력 12개 × 2회  ·  최대 512토큰  ·  배치 1  ·  greedy", 18, MUTED)
    keys = [item for item in COLORS if any(r["kind"] == item for r in rows.values())]
    start = WIDTH - 30
    for key in reversed(keys):
        color, desc = COLORS[key]
        start -= 18 * len(desc) + 40
        rect(start, 68, 14, 14, color, 4)
        text(start + 22, 81, desc, 17, color)
    rect(16, 106, WIDTH - 32, 62, "#e9f0f7", 6)
    text(30, 143, "구현과 초안", 19, weight=700)
    text(LEFT, 131, "첫 토큰을 포함한 처리량 (토큰/초)", 18, weight=700)
    text(975, 143, "한국어 / 250", 18, anchor="middle", weight=700)
    text(1129, 143, "JSON / 32", 18, anchor="middle", weight=700)
    for i in range(len(items)):
        if i % 2:
            rect(16, 176 + i * STEP, WIDTH - 32, STEP, "#f0f5f9", 3)
    delta = 20 if upper <= 160 else 40
    for x in range(0, upper + 1, delta):
        px = round(LEFT + x * SPAN / upper)
        rect(px, 165, 1, bottom - 165, "#c9d7e3")
        text(px, 158, x, 15, MUTED, "middle")
    for i, (name, stats) in enumerate(items):
        y = 176 + i * STEP + 29
        color = COLORS[stats["kind"]][0]
        text(30, y, label(name), 18, color, weight=600)
        rect(LEFT, y - 16, SPAN * stats["wall"] / upper, 18, color, 4)
        text(894, y, f"{stats['wall']:.2f}", 19, color, "end", 700)
        for x, k in ((975, "kmmlu"), (1129, "json")):
            text(x, y, stats[k], 19, INK, "middle", 600)
    text(
        28,
        bottom + 37,
        "전체 출력 토큰 수 ÷ 요청 시간의 합. 오른쪽 정답 수는 별도 시험에서 측정했다.",
        17,
        MUTED,
    )
    text(
        28,
        bottom + 68,
        "모델과 실행기에 따라 출력 내용, 응답 길이, 시간 측정 구간이 다르다. 로짓 검증 범위는 본문을 참조한다.",
        17,
        MUTED,
    )
    nodes.append("</g></svg>")
    return "\n".join(nodes) + "\n"
