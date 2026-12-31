"""Recreate the signed INT8 figure from the independently checked W3 evidence."""

import argparse
from pathlib import Path

import evidence as ev
import signed_check as check


def render(summary):
    timings = {(r["k"], r["positions"]): r["speedup"] for r in summary["cold"]}
    results = {r["task"]: r for r in summary["replies"]}
    ink, muted, teal, amber = "#132f40", "#476274", "#00776d", "#aa440e"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1112" height="770" viewBox="0 0 1112 770" role="img" aria-labelledby="title desc">',
        '<title id="title">W3 모델의 INT8 어텐션 투영 속도 변화</title>',
        '<desc id="desc">기존 투영의 소요 시간을 Rust 커널 시간으로 나눴다. 1배 위는 개선이다. 아래에는 실제 모델의 디코딩 속도를 표시했다.</desc>',
        '<rect width="1112" height="770" rx="14" fill="#f6f8fb"/>',
        '<g font-family="Noto Sans CJK KR, Apple SD Gothic Neo, sans-serif" style="font-variant-numeric: tabular-nums">',
    ]

    def label(x, y, s, *, size=15, weight=400, color=ink, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}">{s}</text>'
        )

    def rect(x, y, w, h, color, radius=0):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>'
        )

    label(30, 40, "한 번에 계산한 위치 수에 따른 INT8 투영 속도", size=25, weight=700)
    label(
        30,
        72,
        "DGX Spark 한 대  ·  각 층의 실제 가중치와 합성 입력  ·  기존 시간 ÷ CUDA Rust 시간  ·  1배보다 크면 개선",
        color=muted,
    )
    for col, (k, title) in enumerate(
        (
            (2048, "입력     QKV와 Z  /  선형 어텐션 30층"),
            (4096, "출력     선형과 희소 어텐션 40층"),
        )
    ):
        left = 24 + col * 540
        rect(left, 93, 524, 502, "#ffffff", 12)
        label(left + 17, 127, title, size=18, weight=700)

        def xpos(ratio, left=left):
            return round(left + 72 + 530 * (ratio - 0.8), 2)

        zero = xpos(1)
        for j in range(4, 8):
            x = xpos(j / 5)
            label(x, 161, f"{j / 5:.1f}×", size=13, color=muted, align="middle")
            rect(x, 171, 1 if j != 5 else 2, 407, "#dde7eb" if j != 5 else "#587383")
        label(left + 24, 161, "위치", size=13, color=muted)
        label(left + 498, 161, "배율", size=13, color=muted, align="end")
        for n in range(1, 17):
            y = 185 + (n - 1) * 25.4
            label(left + 45, round(y + 5, 1), n, align="end", color=muted)
            if (k, n) not in timings:
                label(left + 498, round(y + 5, 1), "—", align="end", color=muted)
                continue
            v = timings[k, n]
            ev.check(0.8 < v < 1.42, "Revisit figure scale")
            color = teal if v > 1 else amber
            x = xpos(v)
            rect(min(x, zero), round(y - 3, 1), round(abs(x - zero), 2), 6, color, 2)
            svg.append(f'<circle cx="{x}" cy="{y:.1f}" r="5.5" fill="{color}"/>')
            label(
                left + 498,
                round(y + 5, 1),
                f"{v:.3f}×",
                weight=700,
                color=color,
                align="end",
            )
    label(30, 621, "—  이 경로로 측정하지 않은 폭", color=muted, size=14)
    rect(24, 641, 1064, 106, ink, 12)
    label(
        43,
        670,
        "전체 모델   ·   MTP7로 128토큰 생성   ·   첫 토큰 이후 초당 토큰 수 중앙값   ·   각 조건 8회",
        color="#d6eaf1",
    )
    for x, name, key in ((43, "한국어", "short"), (583, "코드", "code")):
        r = results[key]
        label(
            x,
            716,
            f"{name}     {r['lane']:.2f} → {r['signed']:.2f}    ({r['speedup']:.3f}×)",
            size=21,
            weight=700,
            color="white",
        )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ev.OUT.parent / "signed-w3")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    d = ev.read(a.folder / "ring-mid.json")
    ctrl = ev.read(ev.OUT.parent / "parity-model" / "ring-mid.json")
    summary = check.table(d["signed"], ctrl)
    ev.check(
        summary == ev.read(a.folder / "ring-mid-proof.json")["signed"],
        "Inconsistent timings",
    )
    chart = render(summary)
    path = a.folder / "projections.svg"
    if a.write:
        path.write_text(chart, encoding="utf-8")
    ev.check(path.read_text(encoding="utf-8") == chart, "Stale projection figure")
    print("Matched 26 INT8 projection widths and both responses")
