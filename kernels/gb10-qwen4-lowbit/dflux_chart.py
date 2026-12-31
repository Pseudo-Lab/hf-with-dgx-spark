"""Show why more tokens per verification do not guarantee faster decoding."""

import math
from html import escape


def chart(result):
    detail = result["metrics"]
    labels = {"code": "코드", "json": "JSON", "prose": "서술", "reason": "추론"}
    pairs = list(
        zip(detail["mtp"]["questions"], detail["dflux"]["questions"], strict=True)
    )
    diff = [100 * (q["all"] / p["all"] - 1) for p, q in pairs]
    scale = max(5, math.ceil(max(map(abs, diff)) / 5) * 5)
    wins = sum(x > 0 for x in diff)
    ink = "#143347"
    muted = "#486476"
    green = "#006D63"
    blue = "#295DAB"
    copper = "#A54B12"
    gray = "#D9E5E8"
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="910" viewBox="0 0 1140 910" role="img" aria-labelledby="title desc">',
        '<title id="title">초안 모델에 따라 달라지는 검증 횟수와 처리량</title>',
        f'<desc id="desc">같은 Channel4에서 MTP보다 DFlux가 빠른 질문은 12개 중 {wins}개다. 검증 한 번에 내보낸 토큰과 초당 검증 횟수를 곱하면 디코딩 속도가 된다.</desc>',
        '<rect width="1140" height="910" fill="#ffffff"/>',
        '<g font-family="Noto Sans CJK KR, Noto Sans KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif">',
    ]

    def label(x, y, value, size=17, color=ink, weight=400, align="start"):
        items.append(
            f'<text x="{x:.2f}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{escape(str(value))}</text>'
        )

    def rect(x, y, w, h, color):
        items.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="2" fill="{color}"/>'
        )

    label(36, 50, "검증 한 번에 몇 토큰을 보내고, 초당 몇 번 검증했나", 26, ink, 700)
    label(1100, 49, "Qwen4-35B-A3B    /    GB10", 16, muted, 600, "end")
    for x, t in (
        (36, "모델과 초안"),
        (446, "토큰 / 검증"),
        (698, "검증 / 초"),
        (1056, "디코딩 토큰 / 초"),
    ):
        label(x, 99, t, 17, muted, 600, "start" if x == 36 else "end")
    rect(32, 116, 1073, 2, gray)
    for i, (name, title, color) in enumerate(
        [
            ("mtp", "Channel4  ·  MTP7", blue),
            ("dflux", "Channel4  ·  DFlux W4", green),
            ("hibana", "Hibana fast W3", muted),
        ]
    ):
        row = detail[name]["total"]
        y = 151 + 46 * i
        if i == 1:
            rect(28, y - 30, 1082, 44, "#EAF6F3")
        label(36, y, title, 18, color, 700)
        label(446, y, f"{row['tokens_per_round']:.3f}", 19, ink, 500, "end")
        label(516, y, "×", 21, muted, 500, "middle")
        label(698, y, f"{1000 / row['ms_per_round']:.2f}", 19, ink, 500, "end")
        label(764, y, "=", 21, muted, 500, "middle")
        label(1056, y, f"{row['decode']:.2f}", 21, color, 700, "end")
    label(
        36,
        291,
        "전달한 토큰 수를 썼다.  외부 구현은 가중치와 정지 처리가 달라 같은 출력 조건으로 볼 수 없다.",
        16,
        muted,
    )
    rect(32, 319, 1072, 2, gray)
    label(36, 370, "첫 토큰 포함 처리량이 MTP7에서 DFlux로 바뀐 정도", 25, ink, 700)
    label(1100, 368, f"12개 질문 중 {wins}개 개선", 18, green, 700, "end")
    label(242, 415, f"−{scale}%   느려짐", 16, copper, 600)
    label(633, 415, "0%", 16, muted, 500, "middle")
    label(1024, 415, f"빨라짐   +{scale}%", 16, green, 600, "end")
    for j in (242, 633, 1024):
        rect(j - 1, 429, 2, 394, gray)
    for i, ((p, q), change) in enumerate(zip(pairs, diff, strict=True)):
        y = 452 + 33 * i
        color = green if change > 0 else copper
        label(36, y, f"{i + 1:02d}", 16, muted)
        label(81, y, labels[p["kind"]], 17, ink, 500)
        x = 633 + 391 * change / scale
        rect(min(x, 633), y - 15, abs(x - 633), 17, color)
        label(
            x + 8 if change >= 0 else x - 8,
            y,
            f"{change:+.1f}%",
            16,
            color,
            600,
            "start" if change >= 0 else "end",
        )
    label(
        36,
        870,
        "질문마다 두 태그를 각각 두 번 실행했다.  같은 질문의 네 응답 시간을 합쳐 처리량 비율을 계산했다.",
        16,
        muted,
    )
    return "\n".join([*items, "</g></svg>", ""])
