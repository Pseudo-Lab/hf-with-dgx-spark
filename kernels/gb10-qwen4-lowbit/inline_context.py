"""Render paired W3 changes and separate TensorFold clocks at 12 prompt lengths."""

import argparse
from html import escape

import adaptive_window_check as window
import context_trials as peer
import evidence as ev

INK = "#142d40"
MUTED = "#40596a"
TEAL = "#006b63"
BLUE = "#2d54a0"
RUST = "#9d461a"
FONT = "Noto Sans CJK KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif"


def comparison():
    samples = ev.read(window.INLINE_DIR / "summary.json")
    partner = peer.audit(ev.read(peer.OUT / "tensorfold.json"))
    outside = {r["index"]: r for r in partner["stock"] if r["width"] == 1}
    rows = []
    for band, keys in window.ctx.BANDS.items():
        for i, row in zip(keys, samples[band]["results"], strict=True):
            ref = outside[i]
            ev.check(
                row["index"] == i
                and row["length"] == peer.LENGTHS[i]
                and row["tokens"] == peer.LIMIT,
                "Wrong cohort",
            )
            left, right = (row["times"][name] for name in ("gate16", "inline-mixer16"))
            first = 100 * (1 - right["ttft_s"] / left["ttft_s"])
            gain = 100 * (left["wall_s"] / right["wall_s"] - 1)
            ev.check(0 < first <= 10 and 0 < gain <= 10, "Outside fixed figure axes")
            rows.append(
                (
                    i,
                    row["length"],
                    first,
                    gain,
                    ref["ttft_s"],
                    right["ttft_s"],
                    ref["wall_tps"],
                    right["wall_tps"],
                )
            )
    return rows


def render(rows):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="796" viewBox="0 0 1180 796" role="img" aria-labelledby="title description">',
        '<title id="title">Qwen 4의 입력 길이에 따른 프리필 최적화 효과</title>',
        '<desc id="description">왼쪽은 같은 W3 모델에서 커널 두 개만 바꾼 효과, 오른쪽은 측정 방식이 다른 TensorFold와 KREW의 수치다. 표의 한 행은 한 프롬프트에 해당한다.</desc>',
        f'<g font-family="{FONT}">',
    ]

    def rect(x, y, w, h, c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}"/>')

    def text(x, y, s, size=18, c=INK, bold=False, align="start"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{c}">{escape(str(s))}</text>'
        )

    def right(x, y, s, **opts):
        text(x, y, s, align="end", **opts)

    def middle(x, y, s, **opts):
        text(x, y, s, align="middle", **opts)

    rect(0, 0, 1180, 796, "#ffffff")
    rect(30, 28, 7, 66, TEAL)
    text(
        52,
        54,
        "입력이 길수록 프리필 단축이 전체 속도에 더 크게 반영됐다",
        28,
        bold=True,
    )
    text(
        52,
        87,
        "Qwen4-35B-A3B   /   GB10 한 대   /   요청 1개씩   /   첫 토큰 포함 128토큰 생성   /   접두사 재사용 없음",
        17,
        MUTED,
    )
    rect(30, 116, 596, 38, "#e4f3f0")
    rect(636, 116, 514, 38, "#e9eef9")
    middle(
        328,
        142,
        "같은 W3에서 감쇠 계산과 잔차 혼합을 통합한 효과",
        size=18,
        c=TEAL,
        bold=True,
    )
    middle(893, 142, "별도 환경의 공개 FP8과 로컬 W3", size=18, c=BLUE, bold=True)
    for x, s, c in (
        (110, "입력", INK),
        (270, "첫 토큰 단축", TEAL),
        (501, "전체 속도 증가", BLUE),
        (764, "첫 토큰까지", INK),
        (1020, "전체 처리량", INK),
    ):
        middle(x, 183, s, bold=True, c=c)
    middle(110, 212, "토큰 수", size=16, c=MUTED)
    for x in (176, 407):
        for j in (0, 5, 10):
            middle(x + 13 * j, 212, f"{j}%", size=14, c=MUTED)
    for x, s in ((764, "초"), (1020, "토큰/초")):
        middle(x - 58, 212, "공개 FP8", size=16, c=MUTED)
        middle(x + 58, 212, "W3", size=16, c=BLUE, bold=True)
        right(x + 115, 183, s, size=14, c=MUTED)
    for i, (_, n, first, gain, ref_t, t, ref_rate, rate) in enumerate(rows):
        y = 224 + i * 39
        rect(30, y, 1120, 39, "#f1f5f9" if (i // 2) % 2 == 0 else "#ffffff")
        text(45, y + 26, "코드" if i % 2 else "산문", 17, MUTED)
        right(148, y + 26, f"{n:,}", bold=True)
        for x, z, color in ((176, first, TEAL), (407, gain, BLUE)):
            for j in (0, 5, 10):
                rect(x + j * 13, y, 1, 39, "#c7d3da")
            rect(x, y + 14, 13 * z, 12, color)
            right(x + 201, y + 26, f"{z:.2f}%", c=color, bold=True)
        for x, z, fmt, c, bold in (
            (746, ref_t, ".3f", MUTED, False),
            (852, t, ".3f", RUST if t > ref_t else BLUE, True),
            (1001, ref_rate, ".2f", MUTED, False),
            (1118, rate, ".2f", BLUE, True),
        ):
            right(x, y + 26, format(z, fmt), c=c, bold=bold)
    rect(631, 155, 1, 537, "#b8c8d1")
    rect(886, 155, 1, 537, "#b8c8d1")
    rect(30, 692, 1120, 1, "#b8c8d1")
    text(
        39,
        729,
        "로컬은 W3와 MTP7을 고정하고 순서를 바꿔 두 번 측정했다. 공개 FP8은 TensorFold 1.6.0의 서버 측정 3회 중앙값이다.",
        16,
        MUTED,
    )
    text(
        39,
        761,
        "가장 긴 두 입력은 로컬의 첫 토큰이 늦었다. 가중치, 생성 내용과 측정 경계가 달라 오른쪽 표로 커널 단독 효과를 계산할 수 없다.",
        16,
        RUST,
    )
    return "\n".join(parts + ["</g>", "</svg>", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = render(comparison())
    path = window.INLINE_DIR / "compare.svg"
    if args.write:
        path.write_text(result, encoding="utf-8")
    ev.check(path.read_text(encoding="utf-8") == result, "Stale prompt chart")


if __name__ == "__main__":
    main()
