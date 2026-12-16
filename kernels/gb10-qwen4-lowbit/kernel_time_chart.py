"""Render a self-contained comparison of full-model CUDA event durations."""

import argparse
import json
from html import escape

from kernel_time_check import OUT, check, require

COLORS = ("#005D66", "#287DAB", "#8469AC", "#CA6417", "#D7DFE8")
CATEGORIES = (
    "전문가 투영",
    "어텐션 입출력 투영",
    "잔차 혼합 투영",
    "게이트·K/V",
    "그 외",
)
W, H = 950, 610


def values(row):
    p = row["percent"]
    selected = [
        p["expert_up"] + p["expert_down"],
        p.get("attn_in", 0) + p.get("attn_out", 0),
        p.get("hcproj", 0),
        p.get("gate_kv", 0),
    ]
    return [*selected, 100 - sum(selected)]


def render(rows):
    data = {(r["method"], r["case"], r["phase"]): r for r in rows}
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="heading description">',
        '<title id="heading">GB10에서 실행한 Qwen 4의 CUDA 커널 시간 비중</title>',
        '<desc id="description">초안을 사용하면 전문가 투영이 디코딩 커널의 약 40%를 차지한다. 초안이 없으면 어텐션 입출력 투영이 약 36%를 차지한다.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Noto Sans CJK KR, Noto Sans KR, sans-serif" fill="#142936">',
    ]

    def label(x, y, value, size=14, weight=400, anchor="start", color="#142936"):
        s.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(value)}</text>'
        )

    label(28, 38, "Qwen 4  ·  GB10에서 측정한 CUDA 커널 시간", 23, 700)
    label(
        28,
        65,
        "가로 막대는 각 구간에서 실행된 커널 시간의 합을 100%로 표시합니다.",
        14,
        400,
        color="#495E6D",
    )
    for x, c, n in zip((28, 200, 407, 599, 765), COLORS, CATEGORIES, strict=True):
        s.append(f'<rect x="{x}" y="87" width="16" height="16" rx="2" fill="{c}"/>')
        label(x + 24, 101, n, 14, 600)
    for phase, y0, title in (
        ("prefill", 141, "첫 토큰까지"),
        ("decode", 355, "이후 127토큰"),
    ):
        label(28, y0, title, 17, 700)
        label(920, y0, "합계 (ms)", 13, 500, "end", "#495E6D")
        for i, (method, case) in enumerate(
            (
                ("greedy", "short"),
                ("greedy", "code"),
                ("mtp7", "short"),
                ("mtp7", "code"),
            )
        ):
            row = data[(method, case, phase)]
            y = y0 + 15 + 39 * i
            name = "초안 없음" if method == "greedy" else "MTP 7"
            length = "49" if case == "short" else "847"
            label(28, y + 20, name, 14, 600)
            label(165, y + 20, length + "토큰", 13, 400, "end")
            x = 180.0
            for j, v in enumerate(values(row)):
                if v <= 0:
                    continue
                width = 6.45 * v
                s.append(
                    f'<g><title>{CATEGORIES[j]} {v:.2f}%</title><rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="29" fill="{COLORS[j]}"/></g>'
                )
                if width > 42:
                    label(
                        x + width / 2,
                        y + 20,
                        f"{v:.1f}",
                        14,
                        600,
                        "middle",
                        "#142936" if j == 4 else "#FFFFFF",
                    )
                x += width
            label(920, y + 20, f"{row['kernel_ms']:,.1f}", 14, 600, "end")
    s.append('<path d="M28 542H922" stroke="#D7DFE8"/>')
    label(
        28,
        568,
        "입력 길이는 각각 49토큰과 847토큰입니다. 각 조건에서 128토큰을 생성했습니다.",
        14,
        color="#495E6D",
    )
    label(
        28,
        590,
        "동시에 실행된 커널의 시간도 각각 더했습니다. 합계는 사용자가 기다린 시간과 다릅니다.",
        14,
        color="#495E6D",
    )
    return "\n".join([*s, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    doc = check(json.loads((OUT / "kernel-time.json").read_bytes()))
    path = OUT / "kernel-time.svg"
    img = render(doc)
    if args.write:
        path.write_text(img)
    require(path.read_text() == img, "Stale CUDA time chart")
