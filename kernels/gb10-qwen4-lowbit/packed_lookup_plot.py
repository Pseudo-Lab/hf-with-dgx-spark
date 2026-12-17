"""Plot the same-profile effect of input lookup, including the first token."""

import argparse
from html import escape
from pathlib import Path

import evidence as ev
import packed_lookup_check as check

ROWS = (
    ("single", "한 곳만 수정", 7),
    ("repeated", "여러 곳 수정", 2),
    ("other", "요약 등 대조군", 3),
    ("all", "전체 요청", 12),
)
METHODS = (
    ("mtp", "MTP 7", "#74899b"),
    ("lookup", "길이별 제한", "#346aaf"),
    ("wide", "긴 제안", "#007a6b"),
)


def chart(data):
    assert set(data) == set(check.PROFILES)
    max_rate = max(
        t["wall"]
        for profile in data.values()
        for g, _, _ in ROWS
        for v in profile["groups"][g].values()
        for t in v["repeats"]
    )
    limit = (int(max_rate // 50) + 1) * 50
    blue = "#182f44"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 746" width="1160" height="746" role="img" aria-labelledby="title desc">',
        '<title id="title">W3과 P4의 편집 유형별 생성 처리량</title>',
        '<desc id="desc">세 가지 제안 방식의 첫 토큰 포함 처리량을 두 번 측정했다. 각 행 맨 오른쪽 수치는 MTP 7 대비 긴 제안의 속도 배율이다.</desc>',
        '<rect width="1160" height="746" rx="14" fill="#f6f9fb"/>',
        '<g font-family="Noto Sans CJK KR, Noto Sans KR, sans-serif">',
    ]

    def label(x, y, s, n=16, *, heavy=False, end=False, ink=blue):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{n}" font-weight="{700 if heavy else 400}" text-anchor="{"end" if end else "start"}" fill="{ink}">{escape(s)}</text>'
        )

    def rect(x, y, w, h, c, r=0):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{c}"/>'
        )

    label(
        26, 41, "편집할 곳이 많아도 원문을 길게 제안하는 편이 빠를까?", 26, heavy=True
    )
    label(
        26, 76, "Qwen 4  ·  GB10 한 대  ·  첫 토큰 포함 처리량(토큰/초)  ·  배치 1", 17
    )
    for i, (_, name, color) in enumerate(METHODS):
        rect(26 + i * 140, 99, 23, 13, color, 3)
        label(58 + i * 140, 112, name, 15, heavy=True)
    label(472, 112, "가는 선은 각 회차의 범위, 숫자는 두 회차를 합친 처리량", 15)
    for i, (g, name, n) in enumerate(ROWS):
        y = 188 + i * 118
        rect(16, y, 1128, 111, "#e4f2f0" if g == "all" else "#fff", 6)
        label(30, y + 47, name, 17, heavy=True)
        label(30, y + 74, f"{n}건", 16)
        for j, s in enumerate(check.PROFILES):
            base = 194 + 476 * j
            p = data[s]["groups"][g]
            if i == 0:
                label(
                    base, 154, ("W3 · ring-mid", "P4 · microscale")[j], 19, heavy=True
                )
                label(base + 440, 154, "긴 제안 / MTP", 15, end=True, heavy=True)
                label(base, 178, "0", 13, ink="#4d6378")
                label(base + 294, 178, str(limit), 13, end=True, ink="#4d6378")
            for m in range(3):
                rect(base + m * 147, y + 7, 1, 97, "#dce6eb")
            for k, (key, _, color) in enumerate(METHODS):
                a = p[key]
                ev.check(
                    a["requests"] == 2 * n and len(a["repeats"]) == 2,
                    "Need two repeats",
                )
                y0 = y + 15 + k * 31
                rates = [v["wall"] * 294 / limit for v in a["repeats"]]
                rect(base, y0, 294 * a["wall"] / limit, 19, color, 3)
                rect(
                    base + min(rates), y0 + 8, max(1, max(rates) - min(rates)), 3, blue
                )
                for v in rates:
                    rect(base + v, y0 + 5, 1, 9, blue)
                label(base + 348, y0 + 16, f"{a['wall']:.1f}", 15, end=True, heavy=True)
            ratio = p["wide"]["wall"] / p["mtp"]["wall"]
            label(
                base + 439,
                y + 62,
                f"{ratio:.2f}×",
                18,
                heavy=True,
                end=True,
                ink="#00695c" if ratio >= 1 else "#984309",
            )
    label(
        26,
        689,
        "각 열의 동일한 양자화 가중치로 한 토큰씩 생성했을 때와 모든 토큰, 로짓, 종료 캐시가 일치했다.",
        16,
    )
    label(
        26,
        719,
        "두 방식 모두 최대 127토큰이다. 두 모델의 출력 길이가 다를 수 있어 배율은 각 열 안에서만 비교한다.",
        16,
    )
    return "\n".join([*parts, "</g>", "</svg>", ""])


def main(folder, write):
    content = chart(ev.read(folder / "summary.json")).encode()
    output = folder / "rates.svg"
    if write:
        output.write_bytes(content)
    ev.check(output.read_bytes() == content, "Stale packed lookup comparison")
    print("Verified packed-lookup rates across both weight layouts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=check.OUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    main(a.folder, a.write)
