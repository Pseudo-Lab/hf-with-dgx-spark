"""Plot which expert swaps change the first greedy token, before scoring text."""

import argparse
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import arithmetic_swap_check as check
import evidence as ev

INK = "#142b43"
GRAY = "#53667c"
TEXT = {2: "#", 16: "1", 19: "4", 332: "**"}
COLORS = {2: "#923d66", 16: "#1e639d", 19: "#007664", 332: "#a5440b"}


def render(d, summary):
    rows = d["rows"]["43"]
    title = "43 + 19의 첫 토큰이 바뀌는 위치"
    description = "한 번에 한 투영을 바꾸면 W3에서 9개, Channel4에서 14개가 첫 토큰을 바꿨다. 470가지 조합에서 6으로 시작한 답은 없었다."
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="648" viewBox="0 0 1140 648" role="img" aria-labelledby="heading caption">',
        f'<title id="heading">{title}</title>',
        f'<desc id="caption">{description}</desc>',
        '<rect width="1140" height="648" rx="10" fill="#f7f9fc"/>',
        '<g font-family="Noto Sans CJK KR, Noto Sans KR, sans-serif">',
    ]

    def text(x, y, value, size=15, color=INK, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(str(value))}</text>'
        )

    def rect(x, y, w, h, color, r=3, desc=""):
        tag = f"<title>{escape(desc)}</title>" if desc else ""
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="{r}">{tag}</rect>'
        )

    text(32, 43, title, 28, INK, 700)
    text(
        32,
        74,
        "Qwen4-35B-A3B  ·  같은 질문으로 전문가 투영만 바꿔 첫 단계의 전체 어휘를 다시 계산했다.",
        16,
        GRAY,
    )
    counts = Counter(v["id"] for v in rows.values())
    ev.check(
        counts == {16: 268, 19: 149, 332: 38, 2: 15}, "Unknown output distribution"
    )
    for i, key in enumerate((16, 19, 332, 2)):
        x = 33 + i * 159
        rect(x, 96, 36, 30, COLORS[key])
        text(x + 18, 117, TEXT[key], 17, "#ffffff", 700, "middle")
        text(x + 48, 117, f"{counts[key]}회", 16, INK, 600)
    text(1104, 117, "470가지 조합 중 6으로 시작한 경우는 0회", 16, INK, 700, "end")
    rect(32, 146, 1076, 1, "#cfdae5", 0)
    text(32, 181, "투영 하나만 교체", 19, INK, 700)
    text(
        1104,
        181,
        "열은 0부터 센 층 번호다. 색칠한 칸은 첫 토큰이 달라진 경우다.",
        14,
        GRAY,
        400,
        "end",
    )
    left = 204
    for j in range(40):
        if j % 5 == 0 or j == 39:
            text(left + 22 * j + 10, 210, j, 13, GRAY, 500, "middle")

    for idx, (name, mask) in enumerate(zip(check.MODELS, (0, check.ALL), strict=True)):
        mark = "W3" if not idx else "Channel4"
        initial = rows[check.label(mask)]["id"]
        anchor = 235 + idx * 76
        for side, word in enumerate(("상향", "하향")):
            y = anchor + 31 * side
            text(32, y + 2, mark + "  ·  " + word, 15, INK, 600)
            text(189, y + 2, TEXT[initial] + " 시작", 13, GRAY, 400, "end")
            for j in range(40):
                direction = check.NAMES[2 * j + side]
                original = direction not in summary["changed"]
                observed = rows[check.label(mask ^ (1 << (2 * j + side)))]["id"]
                shifted = observed != initial
                color = COLORS[observed] if shifted else "#e1e8f0"
                x = left + 22 * j
                rect(
                    x,
                    y - 16,
                    20,
                    26,
                    color,
                    3,
                    f"{mark} {j}층 {word} → {TEXT[observed]}",
                )
                if shifted:
                    text(x + 10, y + 3, TEXT[observed], 14, "#ffffff", 700, "middle")
                elif original:
                    text(x + 10, y + 2, "–", 14, GRAY, 500, "middle")
    text(
        32,
        376,
        "회색은 첫 토큰 유지  ·  대시는 두 모델의 저장 가중치가 같은 투영  ·  상향에는 게이트가 포함된다.",
        14,
        GRAY,
    )
    rect(32, 396, 1076, 1, "#cfdae5", 0)
    text(32, 430, "0층부터 누적 교체", 19, INK, 700)
    text(
        1104,
        430,
        "한 칸은 투영 한 개다. 층마다 표시된 순서로 바꾸고 그때마다 다시 생성했다.",
        14,
        GRAY,
        400,
        "end",
    )
    for j in range(0, 81, 10):
        text(left + j * 11, 457, j, 13, GRAY, 500, "middle")
    for index, (name, mask) in enumerate(
        zip(check.MODELS, (0, check.ALL), strict=True)
    ):
        for side, word in enumerate(("상향 먼저", "하향 먼저")):
            y = 482 + index * 61 + side * 27
            text(
                32,
                y,
                ("W3" if not index else "Channel4") + "  ·  " + word,
                14,
                INK,
                500,
            )
            active = mask
            for j in range(80):
                i = j ^ side
                active ^= 1 << i
                token = rows[check.label(active)]["id"]
                rect(
                    left + 11 * j,
                    y - 15,
                    10,
                    20,
                    COLORS[token],
                    1,
                    f"{j + 1}회 · {check.NAMES[i]} → {TEXT[token]}",
                )
    text(
        32,
        621,
        "이 그림은 답변의 시작만 보여 준다. 같은 가중치를 만드는 중복 조합이 있어 빈도를 정답률로 해석할 수 없다.",
        15,
        GRAY,
    )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=check.OUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    path = a.folder / "first.svg"
    s = render(ev.read(a.folder / "result.json"), ev.read(a.folder / "summary.json"))
    if a.write:
        path.write_text(s)
    ev.check(path.read_text() == s, "Changed first-token chart")


if __name__ == "__main__":
    main()
