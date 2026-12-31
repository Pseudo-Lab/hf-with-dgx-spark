"""Show the *within-run* changes on each fixed prompt. Standard library only."""

import argparse
import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape

import evidence as ev

ROOT = ev.OUT.parent / "dash"
CASES = (
    ("code", "코드", 400),
    ("prose", "산문", 400),
    ("ko-table", "한국어 표", 256),
    ("ko-explain", "한국어 설명", 256),
)
PAIRS = (
    ("summary", "mtp", "reuse", "반복 구간 재사용", "MTP 7 → 짧은 반복 7"),
    ("wide", "reuse", "wide", "제안 길이 확대", "짧은 반복 7 → 긴 반복 15"),
    ("series", "wide", "series", "숫자 필드 연장", "긴 반복 15 → 숫자 연장 15"),
    ("double", "series", "double", "두 블록 검증", "숫자 연장 15 → 최대 31"),
    ("quad", "double", "quad", "네 블록 검증", "최대 31 → 최대 63"),
    ("tiles", "quad", "tiles", "전문가 가중치 공유", "최대 8 → 최대 32개 공유"),
    ("panels", "tiles", "panels", "출력층 선별", "8개 → 최대 32개"),
    ("octet", "panels", "octet", "검증 구간", "63개 → 127개"),
    ("attention", "octet", "attention", "어텐션 입력", "16개 → 최대 32개"),
    ("mixer", "attention", "mixer", "잔차 혼합", "16개 → 최대 128개"),
)


def paired(rows, before, after):
    fields = {}
    for r in rows:
        if r["method"] not in (before, after):
            continue
        key = (r["method"], r["task"])
        n = {task: count for task, _, count in CASES}.get(r["task"])
        lo, val, hi = map(float, (r["lo"], r["decode_median"], r["hi"]))
        ev.check(
            key not in fields
            and n == int(r["tokens"]) == int(r["limit"])
            and 0 < lo <= val <= hi
            and math.isfinite(hi),
            "Unexpected crossover summary",
        )
        fields[key] = val
    ev.check(len(fields) == 2 * len(CASES), "Missing crossover rate")
    out = []
    for task, _, _ in CASES:
        a, b = fields[before, task], fields[after, task]
        change = 100 * (b / a - 1)
        ev.check(math.isfinite(change), "Invalid speed change")
        out.append((a, b, change))
    return out


def read(folder):
    result = []
    for source, before, after, _, _ in PAIRS:
        with (folder / (source + ".csv")).open(encoding="utf-8", newline="") as f:
            result.append(paired(csv.DictReader(f), before, after))
    return result


def svg(rows):
    bound = max(10, 10 * math.ceil(max(abs(v) for row in rows for _, _, v in row) / 10))
    ink, soft, good, bad = "#102b44", "#456078", "#006b62", "#a9341b"
    foot = 164 + 89 * len(PAIRS)
    height = foot + 72
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" viewBox="0 0 1120 {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen 4에서 제안과 검증 방식을 바꿀 때의 디코딩 처리량 변화</title>',
        (
            '<desc id="desc">각 행은 별도 실험이다. 각 칸에 같은 실험 안에서 비교한 두 속도와 변화율을 적었다. '
            "영점 왼쪽은 감소, 오른쪽은 증가다. 문항마다 차이가 크다.</desc>"
        ),
        f'<rect width="1120" height="{height}" fill="#fff"/>',
        '<g font-family="Noto Sans CJK KR,Malgun Gothic,Apple SD Gothic Neo,sans-serif">',
    ]

    def label(x, y, s, size=16, color=ink, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{escape(s)}</text>'
        )

    def line(x1, x2, y):
        out.append(f'<path d="M{x1} {y}H{x2}" stroke="#d4dee6" />')

    label(30, 44, "제안과 검증 방식을 바꿨을 때 문항별 디코딩 속도", 27, ink, 700)
    label(1090, 42, "GB10   /   Qwen4-35B-A3B", 16, soft, 700, "end")
    label(
        31,
        75,
        "같은 행의 두 방식을 같은 프로세스에서 비교했습니다. 각 칸은 속도 중앙값의 변화율과 전후 처리량(토큰/초)입니다.",
        16,
        soft,
    )
    line(28, 1092, 96)
    label(32, 132, "비교한 두 방식", 17, ink, 700)
    for j, (_, title, count) in enumerate(CASES):
        x = 366 + 206 * j
        label(x, 125, title, 18, ink, 700, "middle")
        label(x, 148, f"{count}토큰", 14, soft, 400, "middle")

    for i, (spec, values) in enumerate(zip(PAIRS, rows, strict=True)):
        y = 162 + 89 * i
        if i % 2 == 0:
            out.append(
                f'<rect x="28" y="{y}" width="1064" height="89" rx="5" fill="#f1f6fa"/>'
            )
        label(42, y + 36, spec[3], 18, ink, 700)
        label(42, y + 63, spec[4], 15, soft)
        for j, (a, b, change) in enumerate(values):
            x = 366 + 206 * j
            color = good if change >= 0 else bad
            text = f"{change:+.2f}%" if abs(change) >= 0.005 else "0.00%"
            label(x, y + 28, text, 19, color, 700, "middle")
            label(x, y + 52, f"{a:.2f} → {b:.2f}", 16, ink, 400, "middle")
            offset = change * 79 / bound
            out.extend(
                [
                    f'<path d="M{x - 79} {y + 68}h158" stroke="#cbd9e2" stroke-width="2"/>',
                    f'<path d="M{x} {y + 68}h{offset:.3f}" stroke="{color}" stroke-width="7"/>',
                    f'<path d="M{x} {y + 61}v14" stroke="#526b7d" stroke-width="1.5"/>',
                ]
            )
    line(28, 1092, foot)
    label(
        31,
        foot + 29,
        f"막대 범위는 모두 −{bound}% ~ +{bound}%입니다. 가운데 선보다 왼쪽은 감소, 오른쪽은 증가입니다.",
        15,
        soft,
    )
    label(
        31,
        foot + 54,
        "각 행은 별도 측정입니다. 입력은 종류별 한 문항이며 속도에는 첫 토큰 준비 시간이 포함되지 않습니다.",
        15,
        soft,
    )
    out.extend(["</g>", "</svg>"])
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=ROOT)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    expected = svg(read(args.folder))
    path = args.folder / "crossover.svg"
    if args.write:
        path.write_text(expected, encoding="utf-8")
    ev.check(path.read_text(encoding="utf-8") == expected, "Stale crossover chart")
    print(f"Verified {len(PAIRS)} separate crossover measurements on four prompts")
