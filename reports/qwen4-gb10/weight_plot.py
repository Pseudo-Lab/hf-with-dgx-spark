"""Show the layer-wise reversals hidden by a global sum of squared errors."""

import argparse
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
RESULT = BASE / "gb10-01/weight-repair/result.json"
TARGET = BASE / "weight-repair.svg"


def render(data):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="522" viewBox="0 0 1080 522" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen4의 같은 추가 바이트에서 층별로 오차가 더 작은 보정 방식</title>',
        '<desc id="desc">원은 이진 보정, 마름모는 BF16 선택 복원이 우세하다. 3.875비트에서 이진 보정은 80개 중 46개에서 이겼지만 전체 제곱오차는 선택 복원이 더 작았다. 2.875비트에서 64개 항과 비교하면 이진 보정이 78개에서 우세했다.</desc>',
        '<rect width="1080" height="522" rx="16" fill="#f6f8fb"/>',
        '<g font-family="DejaVu Sans, Noto Sans CJK KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif">',
    ]
    navy, grey, green, blue = "#142f4a", "#48647b", "#057065", "#3859ad"

    def text(x, y, value, size=15, color=navy, weight=400, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{value}</text>'
        )

    def mark(x, y, page):
        if page:
            svg.append(f'<path d="M{x} {y - 8} l8 8 -8 8 -8 -8Z" fill="{green}"/>')
        else:
            svg.append(f'<circle cx="{x}" cy="{y}" r="6.3" fill="{blue}"/>')

    text(28, 39, "같은 저장량에서 어느 쪽이 원본에 더 가까웠나", 26, navy, 700)
    text(
        28,
        72,
        "각 표시가 전문가 행렬 하나다. 행렬별 제곱오차가 더 작은 쪽을 표시했다.",
        16,
        grey,
    )
    mark(719, 65, False)
    text(736, 71, "이진 보정", 16, blue, 700)
    mark(859, 65, True)
    text(876, 71, "BF16 선택 복원", 16, green, 700)

    for b, y in [("3", 111), ("2", 303)]:
        rows = data["sets"][b]
        step = 14 if b == "3" else 64

        def loss(name, rows=rows):
            return sum(r["steps"][-1][name]["loss"] for r in rows)

        base = sum(r["base"]["loss"] for r in rows)
        text(
            28,
            y + 8,
            f"전문가 {b}.875비트   ·   이진 항 {step}개와 같은 바이트",
            18,
            navy,
            700,
        )
        text(592, y + 8, "전체 제곱오차 감소", 15, grey)
        for name, x, c in (("binary", 766, blue), ("pages", 909, green)):
            mark(x, y + 2, name == "pages")
            text(x + 16, y + 8, f"{100 * (1 - loss(name) / base):.2f}%", 18, c, 700)
        top = y + 25
        svg.append(
            f'<rect x="21" y="{top}" width="1038" height="128" fill="#fff" rx="8"/>'
        )
        text(39, y + 51, "층 번호", 14, grey)
        for layer in range(40):
            x = 126 + 20 * layer
            if layer % 5 == 0 or layer == 39:
                text(x, y + 51, layer, 13, grey, 400, "middle")
            if layer % 5 == 0 and layer > 0:
                svg.append(f'<path d="M{x - 10} {y + 62}v78" stroke="#dee6ee"/>')
        text(989, y + 51, "우세 횟수", 14, grey, 400, "middle")
        for op, label in enumerate(("게이트·상향", "하향")):
            z = y + 82 + 42 * op
            text(39, z + 5, label, 14, navy, 600)
            count = 0
            for layer, row in enumerate(rows[op::2]):
                here = row["steps"][-1]
                a = here["binary"]["loss"]
                p = here["pages"]["loss"]
                assert a != p
                count += int(a > p)
                svg.append("<g>")
                svg.append(
                    f"<title>{layer}층 {label} · 이진 보정 {a:.6g}, BF16 선택 복원 {p:.6g}</title>"
                )
                mark(126 + 20 * layer, z, a > p)
                svg.append("</g>")
            for x, page in ((954, False), (1006, True)):
                mark(x, z, page)
                text(
                    x + 13,
                    z + 5,
                    count if page else 40 - count,
                    15,
                    green if page else blue,
                    700,
                )
    text(
        28,
        497,
        "모델 원본에서 층마다 전문가 1개를 뽑았다. 전체 감소율은 오차의 합에서 계산하므로 우세 횟수와 순서가 달라질 수 있다.",
        15,
        grey,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    s = render(json.loads(RESULT.read_text()))
    if p.parse_args().write:
        TARGET.write_text(s)
    if TARGET.read_text() != s:
        raise ValueError("Stale weight repair chart")
