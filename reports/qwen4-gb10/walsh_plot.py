"""Plot paired reversals and family-wise intervals from the recorded Qwen4 runs."""

import argparse
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
SPECS = {
    "cross128": (
        "교차 초기화",
        "walsh128",
        "cross128",
        "확장 Walsh",
        "교차 초기화",
        "2875",
        "3875",
    ),
    "walsh128": (
        "확장 Walsh",
        "sign128",
        "walsh128",
        "짝수 패리티",
        "확장 Walsh",
        "2875",
        "3875",
    ),
    "walsh": ("위치별 부호", "same", "walsh", "위치 무관", "위치별 부호", "25", "35"),
}
ORANGE = "#ad4119"
TEAL = "#016861"
NAVY = "#132e4c"
GREY = "#49637c"


def render(data, kind):
    title, a, b, before, after, low, high = SPECS[kind]

    def label(tag):
        return tag[:1] + "." + tag[1:]

    effects = data["effects"]
    l, h = label(low), label(high)
    rows = [
        (l + "비트  ·  " + title, effects[b + "_at_" + low]),
        (h + "비트  ·  " + title, effects[b + "_at_" + high]),
        (before + "  ·  1비트 추가", effects[a + "_width"]),
        (after + "  ·  1비트 추가", effects[b + "_width"]),
        ("두 폭에서 효과의 차이", effects["interaction"]),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1112" height="474" viewBox="0 0 1112 474" role="img" aria-labelledby="title desc">',
        f'<title id="title">Qwen4 전문가의 {title} 효과</title>',
        '<desc id="desc">왼쪽은 같은 450개 질문에서 정오가 바뀐 횟수다. 오른쪽은 정답률 차이와 다섯 비교의 동시 95% 구간이다.</desc>',
        '<rect width="1112" height="474" rx="12" fill="#f6f8fb"/>',
        '<g font-family="DejaVu Sans, Noto Sans CJK KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif">',
    ]

    def text(x, y, value, size=16, color=NAVY, weight=400, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{value}</text>'
        )

    def bar(x, y, width, height, color):
        svg.append(
            f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{height}" fill="{color}"/>'
        )

    text(28, 41, f"Qwen4  ·  {title}와 전문가 비트 수", 24, NAVY, 700)
    text(
        1080, 40, "450문항     /     정답률 차이와 동시 95% 구간", 17, GREY, 500, "end"
    )
    bar(28, 59, 1052, 1, "#c0ccd9")
    text(28, 91, "비교한 조건", 16, GREY, 600)
    text(365, 91, "정답 → 오답", 16, ORANGE, 600, "end")
    text(407, 91, "오답 → 정답", 16, TEAL, 600)
    text(543, 91, "순증", 16, GREY, 600, "middle")
    lim = (
        math.ceil(max(abs(s) for _, v in rows for s in v["simultaneous_pp"]) / 2) * 2
        or 2
    )
    shift = 150 / lim
    for sign in (-1, 0, 1):
        x = 755 + sign * 150
        bar(x, 107, 1, 269, "#8298b0" if sign == 0 else "#d0dae4")
        text(x, 91, f"{sign * lim:+}" if sign else "0", 16, GREY, 600, "middle")
    text(1010, 91, "정답률 차이 (%p)", 16, GREY, 600, "middle")
    scale = 88 / max(1, *(max(v["lost"], v["gained"]) for _, v in rows[:-1]))
    bar(386, 113, 1, 204, "#8096a9")
    for i, (name, v) in enumerate(rows):
        y = 132 + i * 55
        text(28, y + 6, name, 16, NAVY, 600)
        if i < 4:
            for field, sign, color in (("lost", -1, ORANGE), ("gained", 1, TEAL)):
                count = v[field]
                end = 386 + sign * count * scale
                bar(min(end, 386), y - 8, count * scale, 16, color)
                text(
                    end + sign * 7,
                    y + 6,
                    count,
                    16,
                    color,
                    600,
                    "end" if sign < 0 else "start",
                )
        else:
            text(386, y + 6, "상호작용", 15, GREY, 400, "middle")
        text(543, y + 6, f"{v['answers']:+}", 17, NAVY, 700, "middle")
        lo, hi = v["simultaneous_pp"]
        m = v["delta_pp"]
        color = ORANGE if m < 0 else TEAL
        bar(755 + lo * shift, y - 2, (hi - lo) * shift, 4, color)
        for value in (lo, hi):
            bar(754 + value * shift, y - 7, 2, 14, color)
        svg.append(
            f'<circle cx="{755 + m * shift:.2f}" cy="{y}" r="7" fill="{color}" stroke="white" stroke-width="1.5"/>'
        )
        text(1082, y + 5, f"{m:+.2f}  [{lo:+.2f}, {hi:+.2f}]", 15, NAVY, 500, "end")
    bar(28, 387, 1052, 1, "#c0ccd9")
    text(
        28,
        420,
        f"위 두 행은 {before}에서 {after}로 바꾼 효과다. 셋째와 넷째 행은 같은 방식에서 {l}비트를 {h}비트로 늘린 효과다.",
        16,
        GREY,
    )
    text(
        28,
        449,
        "마지막 행은 둘째 행에서 첫째 행을 뺀 값이다. 오른쪽 구간이 0을 지나면 차이의 방향을 확정하기 어렵다.",
        16,
        GREY,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    for name in SPECS:
        folder = BASE / "gb10-01" / (name + "-model")
        chart = render(json.loads((folder / "contrasts.json").read_text()), name)
        target = BASE / (name + "-answers.svg")
        if a.write:
            target.write_text(chart)
        if target.read_text() != chart:
            raise ValueError("Stale answer chart")
