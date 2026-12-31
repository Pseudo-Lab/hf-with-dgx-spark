"""Draw two-token medians for each FIFO cohort from the audited event log."""

import argparse
from html import escape
from pathlib import Path
from statistics import median

import group_prefill_check as c


def timings(root):
    d = c.ev.read(root / "result.json")
    table = c.ev.read(root / "summary.json")["timings"]
    runs = d["runs"]
    c.ev.check([r["mode"] for r in runs] == c.ORDER, "Changed order")
    for r in runs:
        c.trial(r, r["mode"], d["proofs"][0])
    groups = []
    for mode, label in zip(
        c.MODES,
        (
            "일반 프리필",
            "작업표만 고정",
            "그래프 · 한 번에 전달",
            "그래프 · 8개씩 전달",
        ),
        strict=True,
    ):
        records = [r for r in runs if r["mode"] == mode]
        stats = c.stats(records)
        c.ev.check(all(table[mode][k] == v for k, v in stats.items()), "Changed times")
        waves = [w["events"] for r in records for w in r["waves"]]
        width = 8 if mode == "emit" else 32
        for j in range(0, 32, width):
            times = [median(w[j][i] for w in waves) / 1e9 for i in (0, 1)]
            c.ev.check(
                0 < times[0] < times[1] <= 2.6 and len(waves) == 8, "Check ranges"
            )
            groups.append((label if j == 0 else "", f"{j + 1}–{j + width}번", *times))
    return groups


def figure(data):
    ink, muted, blue, yellow = "#112f45", "#486172", "#006e73", "#a64c13"
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="630" viewBox="0 0 1140 630" role="img" aria-labelledby="heading caption">',
        '<title id="heading">Qwen 4 W3에서 32개 요청의 첫 토큰과 둘째 토큰</title>',
        '<desc id="caption">그래프로 프리필하고 요청을 여덟 개씩 전달하면 첫 여덟 요청은 약 0.50초에 첫 토큰을 받는다. 둘째 토큰은 네 그룹 모두 약 2.08초에 나온다.</desc>',
        '<rect width="1140" height="630" fill="white"/>',
        '<g font-family="Noto Sans CJK KR, Noto Sans KR, sans-serif">',
    ]

    def text(x, y, s, size=17, color=ink, bold=False, anchor="start"):
        items.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(s)}</text>'
        )

    def line(x, y, a, b, c, width=1):
        items.append(
            f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{c}" stroke-width="{width}"/>'
        )

    def first(x, y):
        items.append(
            f'<circle cx="{x}" cy="{y}" r="6" fill="{blue}" stroke="#fff" stroke-width="1.5"/>'
        )

    def second(x, y):
        items.append(
            f'<path d="M{x} {y - 8} l8 8 -8 8 -8 -8 z" fill="{yellow}" stroke="#fff" stroke-width="1.5"/>'
        )

    def scale(t):
        return round(326 + 216 * t, 1)

    text(33, 47, "첫 토큰을 먼저 보내면 둘째 토큰도 빨라질까?", 29, ink, True)
    text(
        34,
        80,
        "Qwen4-35B-A3B   /   DGX Spark 1대   /   W3   /   한 번에 32개 요청   /   여덟 번의 중앙값",
        17,
        muted,
    )
    items.append(
        '<rect x="18" y="302" width="1104" height="210" rx="10" fill="#eff8f7"/>'
    )
    text(34, 126, "프리필 방식", 16, muted, True)
    text(221, 126, "요청 순서", 16, muted, True)
    for i in range(6):
        x = scale(i * 0.5)
        text(x, 126, f"{i / 2:g}초", 15, muted, False, "middle")
        line(x, 145, x, 506, "#d3e1e4")
    line(18, 144, 1122, 144, "#9bb1bb")
    first(920, 120)
    text(933, 126, "첫째", 16, blue, True)
    second(1025, 120)
    text(1038, 126, "둘째", 16, yellow, True)
    for i, (name, span, a, b) in enumerate(data):
        y = 172 + 52 * i
        x1, x2 = map(scale, (a, b))
        text(34, y + 7, name, 17, ink, True)
        text(260, y + 7, span, 17, muted, False, "middle")
        line(326, y, x1, y, "#becdd4", 2)
        line(x1, y, x2, y, "#709199", 5)
        first(x1, y)
        second(x2, y)
        text(988, y + 7, f"{a:.3f}초", 18, blue, True, "end")
        text(1099, y + 7, f"{b:.3f}초", 18, yellow, True, "end")
    text(
        34,
        555,
        "첫 8개 요청은 약 0.50초에 첫 토큰을 받지만, 둘째 토큰은 마지막 8개와 함께 약 2.08초에 나온다.",
        18,
        ink,
        True,
    )
    text(
        34,
        590,
        "시간은 각 묶음을 시작한 뒤 로컬에서 토큰이 준비된 시점이다. 그래프 준비 비용과 네트워크 전송은 제외했다.",
        16,
        muted,
    )
    items.append("</g></svg>")
    return "\n".join(items) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=c.OUT)
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    out = a.folder / "timing.svg"
    svg = figure(timings(a.folder))
    if a.write:
        out.write_text(svg)
    c.ev.check(out.read_text() == svg, "First token plot out of date")
    print("Checked 32-slot group timing")
