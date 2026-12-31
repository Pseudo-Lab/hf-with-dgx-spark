"""Build a self-contained, inspectable throughput chart from all answer clocks."""

import math
from html import escape

import evidence as ev


def render(values, names, *, extended=False):
    extra = 235 if extended else 0
    rows = [(name, values[name]["all"]) for name in names]
    ev.check(
        values.keys() == names.keys()
        and len(rows) == (14 if extended else 9)
        and all(
            r["questions"] == 450
            and 0 < r["correct"] <= 450
            and 0 <= r["matching_sequences"] <= 450
            and r["seconds_per_correct"] > 0
            and r["correct_per_minute"] > 0
            and math.isclose(r["seconds_per_correct"] * r["correct_per_minute"], 60)
            for _, r in rows
        ),
        "Missing questions or invalid answer rates",
    )
    ink = "#152e44"
    muted = "#4b6172"
    rust = "#93491a"
    teal = "#00766a"
    grid = "#d8e1e7"
    cool = "#476883"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1136" height="{736 + extra}" viewBox="0 0 1136 {736 + extra}" role="img" aria-labelledby="title desc">',
        '<title id="title">GB10 한 대에서 같은 450문항을 끝낸 경로별 정답 처리량</title>',
        '<desc id="desc">막대 길이는 틀린 응답과 첫 토큰 대기를 포함한 분당 정답 수다. 오른쪽에 정답당 초, 정답 수, BF16 원본과 생성 토큰열 전체가 일치하는 응답 수를 구분해 표시한다.</desc>',
        f'<rect width="1136" height="{736 + extra}" fill="#ffffff"/>',
        '<g font-family="Noto Sans CJK KR, Malgun Gothic, Apple SD Gothic Neo, sans-serif">',
    ]

    def label(x, y, t, size=16, color=ink, weight=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(t))}</text>'
        )

    def box(x, y, w, h, fill, r=0):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'
        )

    label(30, 44, "같은 450문항에서 1분에 얻은 정답 수", 28, ink, 700)
    label(1106, 43, "Qwen4-35B-A3B   /   NVIDIA GB10", 16, muted, 600, "end")
    label(
        30,
        81,
        "오답에 쓴 시간과 첫 토큰 대기를 포함했다. 긴 막대일수록 같은 시간에 더 많은 정답을 얻었다.",
        17,
        muted,
    )
    box(28, 103, 1080, 43, "#edf3f6", 4)
    label(43, 131, "가중치와 실행 경로", 16, ink, 700)
    label(285, 131, "분당 정답 수", 16, ink, 700)
    for x, t in [(816, "정답당 초"), (946, "정답 수"), (1093, "같은 토큰열")]:
        label(x, 131, t, 16, ink, 700, "end")
    limit = 20 * math.ceil(max(row["correct_per_minute"] for _, row in rows) / 20)
    span = 362
    for j in range(5):
        x = 285 + span * j / 4
        box(x, 178, 1, 431 + extra, grid)
        label(x, 169, int(limit * j / 4), 13, muted, 500, "middle")
    for i, (key, row) in enumerate(rows):
        y = 205 + 47 * i + (10 if i >= (5 if extended else 4) else 0)
        rate = row["correct_per_minute"]
        color = (
            teal
            if key.startswith(("ring", "parity"))
            else cool
            if i < (5 if extended else 4)
            else rust
        )
        label(
            43,
            y,
            names[key],
            17,
            ink,
            600 if i in (2, 3) or (extended and i == 4) else 500,
        )
        length = round(rate * span / limit, 2)
        box(285, y - 16, length, 19, color, 2)
        box(round(291 + length, 2), y - 17, 69, 23, "#ffffff")
        label(round(295 + length, 2), y, f"{rate:.2f}", 16, color, 700)
        label(816, y, f"{row['seconds_per_correct']:.3f}", 17, ink, 500, "end")
        label(946, y, row["correct"], 17, ink, 600, "end")
        label(1093, y, row["matching_sequences"], 17, muted, 500, "end")
    box(30, 369 + (47 if extended else 0), 1076, 1, grid)
    box(28, 624 + extra, 1080, 91, "#f1f5f7", 5)
    label(
        45,
        658 + extra,
        "같은 토큰열은 BF16 원본과 종료를 포함해 생성 ID가 모두 일치한 응답 수다. 정답 여부와 별개다.",
        16,
        ink,
        500,
    )
    label(
        45,
        689 + extra,
        "한 번에 요청 하나를 실행했다. 외부 구현마다 가중치와 호출 방식이 달라 개별 커널의 효과는 분리할 수 없다.",
        16,
        muted,
    )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"
