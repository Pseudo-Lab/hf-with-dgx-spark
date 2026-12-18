"""Draw the per-layer W3/P4 choices and count changes for the same experts."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

import evidence as ev
import expert_widths as plan

INK = "#142D46"
SUB = "#4B6376"
TEAL = "#007366"
BLUE = "#3355BE"


def counts(spec):
    masks = []
    series = []
    for name in ("expert4", "expert35"):
        p = spec["plans"][name]
        mask = p["mask"]
        vals = [x.count(4) for x in plan.choices(mask)]
        ev.check(
            vals == p["stats"]["p4_counts"]
            and [mask.count(i) for i in range(4)] == p["stats"]["pairs"],
            "Different layer counts",
        )
        masks.append(mask)
        series.append((vals[::2], vals[1::2]))
    grid = [[0] * 4 for _ in range(4)]
    for a, b in zip(*masks, strict=True):
        grid[a][b] += 1
    ev.check(sum(map(sum, grid)) == 10240, "Missing experts")
    return series, grid


def draw(spec):
    lines, grid = counts(spec)
    changed = 10240 - sum(grid[i][i] for i in range(4))
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="670" viewBox="0 0 1200 670" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen 4 전문가별 W3와 P4 선택</title>',
        f'<desc id="desc">40개 층의 게이트·업과 다운에 P4를 적용한 전문가 수. 10,240개 중 {changed:,}개에서 형식이 달라짐. 오른쪽 표의 행은 expert4, 열은 expert35.</desc>',
        '<rect width="1200" height="670" fill="#FFFFFF"/>',
        '<g font-family="Noto Sans CJK KR,Apple SD Gothic Neo,Malgun Gothic,sans-serif">',
    ]

    def text(x, y, s, size=16, color=INK, weight=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def rule(x, y, u, v, color="#DCE5EC", width=1):
        parts.append(
            f'<path d="M{x},{y} L{u},{v}" stroke="{color}" stroke-width="{width}" fill="none"/>'
        )

    text(36, 43, "QWEN 4    /    40층 × 256개 전문가", 16, TEAL, 700)
    text(36, 88, "3.5비트 한도에서도 다운 투영에 더 자주 P4를 썼다", 31, INK, 700)
    text(
        36,
        123,
        "각 선은 한 층에서 P4를 선택한 전문가 수다. 나머지 전문가는 W3를 쓴다.",
        18,
        SUB,
    )
    rule(36, 145, 1164, 145)
    rule(724, 170, 724, 593)
    for j, side in enumerate(("게이트·업", "다운")):
        base = 366 + j * 222
        text(36, base - 179, side, 20, INK, 700)
        for k, (name, color) in enumerate((("expert4", BLUE), ("expert35", TEAL))):
            x = 277 + k * 210
            rule(x, base - 185, x + 23, base - 185, color, 4)
            if k:
                parts.append(
                    f'<circle cx="{x + 11}" cy="{base - 185}" r="4" fill="{color}"/>'
                )
            text(x + 32, base - 179, f"{name}   {sum(lines[k][j]):,}", 16, color, 700)
        for count in (0, 64, 128, 192, 256):
            y = base - count * 0.56
            rule(80, y, 685, y)
            if count % 128 == 0:
                text(68, y + 5, count, 15, SUB, 400, "end")
        for k, color in enumerate((BLUE, TEAL)):
            coords = [
                (80 + i * 605 / 39, base - v * 0.56) for i, v in enumerate(lines[k][j])
            ]
            points = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
            parts.append(
                f'<polyline points="{points}" stroke="{color}" stroke-width="3.5" stroke-linejoin="round" fill="none"/>'
            )
            if k:
                for i, (x, y) in enumerate(coords):
                    parts.append(
                        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.2" fill="{color}"><title>{i}층 {lines[k][j][i]}개</title></circle>'
                    )
        if j:
            for k in (0, 5, 10, 15, 20, 25, 30, 35, 39):
                text(
                    f"{80 + k * 605 / 39:.2f}",
                    base + 26,
                    f"{k}층",
                    14,
                    SUB,
                    400,
                    "middle",
                )
    text(756, 187, "같은 전문가의 형식 변화", 20, INK, 700)
    text(756, 221, "행은 expert4, 열은 expert35", 16, SUB)
    text(756, 248, "앞은 게이트·업, 뒤는 다운의 비트 수", 16, SUB)
    names = ("3/3", "3/4", "4/3", "4/4")
    for i, name in enumerate(names):
        text(875 + i * 81, 291, name, 16, TEAL, 700, "middle")
        text(809, 336 + i * 58, name, 16, BLUE, 700, "end")
        for j, n in enumerate(grid[i]):
            fill, bg = (
                (INK, "#EEF3F6")
                if i == j
                else (TEAL, "#D8F2EA")
                if n
                else ("#758B9D", "#F8FAFB")
            )
            if n >= 2500:
                fill, bg = "#FFFFFF", INK if i == j else TEAL
            parts.append(
                f'<rect x="{836 + j * 81}" y="{303 + i * 58}" width="77" height="54" rx="4" fill="{bg}"/>'
            )
            text(
                875 + j * 81,
                336 + i * 58,
                f"{n:,}",
                17,
                fill,
                700 if n else 400,
                "middle",
            )
    text(756, 572, f"{changed:,}개 변경", 23, TEAL, 700)
    text(946, 572, f"{10240 - changed:,}개 유지", 23, INK, 700)
    rule(36, 631, 1164, 631)
    text(
        36,
        656,
        "단위는 전문가 수다. 3.5비트는 배율과 색인 등을 포함한 전문가 가중치의 평균 한도다.",
        15,
        SUB,
    )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=plan.OUT)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    raw = draw(ev.read(args.folder / "plan.json"))
    dest = args.folder / "map.svg"
    if args.write:
        dest.write_text(raw)
    ev.check(dest.read_text() == raw, "Different expert map")
    print("10,240 expert pairs and 40 layers verified")
