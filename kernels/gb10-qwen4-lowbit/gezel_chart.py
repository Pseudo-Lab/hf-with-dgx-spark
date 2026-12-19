"""Paired generation speed versus the number of successful tasks per hour."""

import xml.etree.ElementTree as ET
from html import escape

INK = "#142e44"
TEAL = "#06716e"
BLUE = "#2758a3"
MUTED = "#496179"


def chart(summary):
    chunks = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="612" viewBox="0 0 1220 612" role="img" aria-labelledby="title desc">',
        '<title id="title">GB10에서 Qwen 4의 토큰 생성 속도와 시간당 성공 건수 비교</title>',
        '<desc id="desc">Gezel의 43개 작업에서 Q2와 Q3은 모두 Q4_K_M보다 토큰을 빨리 생성했다. 시간당 성공 건수의 95% 구간은 두 모델 모두 기준을 포함한다.</desc>',
        '<rect width="1220" height="612" rx="16" fill="#f5f8fb"/>',
        f'<g font-family="Noto Sans CJK KR,Apple SD Gothic Neo,sans-serif" fill="{INK}">',
    ]

    def label(x, y, msg, size=18, weight=400, color=INK, anchor="start"):
        chunks.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(msg)}</text>'
        )

    def line(x, y, x2, y2, color, width=1):
        chunks.append(
            f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
        )

    label(
        36, 48, "Qwen 4 35B-A3B   /   GB10 한 대 · 동시 요청 1개 · MTP", 20, 700, TEAL
    )
    label(
        36, 94, "토큰을 더 빨리 만들면 같은 시간에 성공하는 작업도 늘어날까?", 33, 700
    )
    label(
        36,
        132,
        "Gezel 공개 기록 645건을 다시 계산했다. 모든 점은 ggml-org Q4_K_M의 결과를 0%로 두고 비교한다.",
        19,
        400,
        MUTED,
    )
    label(36, 190, "가중치", 20, 700)
    label(265, 190, "토큰 생성 속도", 20, 700, TEAL)
    label(737, 190, "시간당 성공 건수", 20, 700, BLUE)

    def at(x, p):
        return round(x + 5.15 * p, 2)

    for center in (505, 980):
        for n in (-40, -20, 0, 20):
            x = at(center, n)
            line(x, 211, x, 478, "#8ea3b5" if n == 0 else "#dce4ec", 2 if n == 0 else 1)
            label(x, 507, "0%" if n == 0 else f"{n:+}%", 16, 500, MUTED, "middle")
    for i, (key, name) in enumerate(
        (
            ("q2", "UD-Q2_K_XL"),
            ("q3", "UD-Q3_K_XL"),
            ("q4-ud", "UD-Q4_K_XL"),
            ("q8", "Q8_0"),
        )
    ):
        v = summary[key]["vs_q4"]
        y = 243 + 66 * i
        label(36, y + 7, name, 20, 600)
        for center, k, color in ((505, "speed", TEAL), (980, "rate", BLUE)):
            delta = (v[k] - 1) * 100
            x = at(center, delta)
            if k == "rate":
                lo, hi = [at(center, (u - 1) * 100) for u in v["rate_interval"]]
                line(lo, y, hi, y, "#92aed7", 5)
                for edge in (lo, hi):
                    line(edge, y - 8, edge, y + 8, color, 2)
            else:
                line(center, y, x, y, "#87cbbe", 7)
            chunks.append(
                f'<circle cx="{x}" cy="{y}" r="9" fill="{color}" stroke="#fff" stroke-width="2"/>'
            )
            label(center + 197, y + 7, f"{delta:+.1f}%", 19, 700, color, "end")
    line(36, 530, 1184, 530, "#cad7e2")
    label(
        36,
        560,
        "왼쪽은 43개 과제별 속도비의 기하평균이다. 오른쪽은 성공 횟수를 실패와 도구 사용까지 포함한 총시간으로 나눴다.",
        17,
        400,
        MUTED,
    )
    label(
        36,
        588,
        "파란 가로선은 과제 단위로 10,000번 다시 뽑은 95% 구간이다. 초안 가중치와 생성한 토큰 수는 모델마다 달랐다.",
        17,
        400,
        MUTED,
    )
    chunks.append("</g></svg>")
    result = "\n".join(chunks) + "\n"
    ET.fromstring(result)
    return result
