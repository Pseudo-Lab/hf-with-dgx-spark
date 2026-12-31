"""Draw the actual wait for both halves of 128 requests. No plotting dependencies."""

import argparse
import math
from html import escape
from pathlib import Path

import batch128_check as check
import evidence as ev

INK = "#10324a"
SOFT = "#426073"
GUIDE = "#d6e2e8"
WAIT = "#c6d4df"
FIRST = "#216098"
DECODE = "#006b60"


def timeline(record):
    ev.check(len(record["runs"]) == len(check.ORDER), "Incomplete ABBA schedule")
    rows = []
    for index, run in enumerate(record["runs"]):
        width = run["width"]
        ev.check(
            type(width) is int
            and check.ORDER[index] == width
            and run["step"] == index
            and len(run["timed"]) * width == check.N,
            "Unexpected 128-request schedule",
        )
        start = 0.0
        for call, ids in zip(run["timed"], check.groups(index), strict=True):
            first, end = (start + call[k] / 1000 for k in ("ttft_ms", "total_ms"))
            ev.check(
                ids == call["requests"] and start < first < end and math.isfinite(end),
                "Unexpected request timing or input order",
            )
            rows.append((index, width, start, first, end))
            start = end
    ev.check(len(rows) == 6, "Incomplete comparison")
    return rows


def budget(record):
    bars = timeline(record)
    costs = {}
    for width in (64, 128):
        runs = [run for run in record["runs"] if run["width"] == width]
        prep = sum(r["setup_s"] for r in runs) / 2
        secs = sum(end - start for _, w, start, _, end in bars if w == width) / 2
        ev.check(0 < prep and math.isfinite(prep), "Invalid graph setup")
        costs[width] = (prep, secs)
    diff = costs[64][1] - costs[128][1]
    extra = costs[128][0] - costs[64][0]
    first_win = max(1, math.floor(extra / diff) + 1) if diff > 0 else None
    return costs, first_win


def project(record):
    costs, first_win = budget(record)
    rows = ["groups,requests,seconds_64,seconds_128"]
    samples = {1, 4, 8, 16, 32}
    if first_win:
        samples.update({max(1, first_win - 1), first_win})
    for k in sorted(samples):
        times = [f"{prep + k * t:.6f}" for prep, t in costs.values()]
        rows.append(",".join([str(k), str(k * check.N), *times]))
    return "\n".join(rows) + "\n"


class Canvas:
    def __init__(self, height, title, desc):
        self.out = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}" '
                f'viewBox="0 0 1040 {height}" role="img" aria-labelledby="title desc">'
            ),
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(desc)}</desc>',
            f'<rect width="1040" height="{height}" fill="#fff"/>',
            (
                '<g font-family="Noto Sans CJK KR, Malgun Gothic, Apple SD Gothic Neo, sans-serif" '
                'style="font-variant-numeric:tabular-nums">'
            ),
        ]
        self.text(32, 46, title, 25, bold=True)

    def text(self, x, y, s, size=16, color=INK, side="start", bold=False):
        self.out.append(
            f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{side}" font-size="{size}" '
            f'fill="{color}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>'
        )

    def rect(self, x, y, width, height, color):
        self.out.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" fill="{color}"/>'
        )

    def render(self):
        return "\n".join([*self.out, "</g>", "</svg>", ""])


def draw(rows):
    canvas = Canvas(
        552,
        "128개 질문이 함께 도착하면 언제 답변을 받나",
        "같은 질문을 64개씩 두 번 또는 128개 한 번에 처리했다. "
        "각 막대의 시작은 제출 시점이다. 오른쪽은 제출 후 첫 토큰과 처리 완료까지의 초 단위 시간이다.",
    )
    label, rect = canvas.text, canvas.rect
    label(
        32,
        79,
        "Qwen4-35B-A3B   /   GB10 한 대   /   64토큰 고정 생성   /   프리필 그룹 8",
        16,
        SOFT,
    )
    for x, name, color in (
        (32, "앞 묶음 대기", WAIT),
        (202, "호출 후 첫 토큰까지", FIRST),
        (426, "나머지 생성과 반환", DECODE),
    ):
        rect(x, 105, 18, 14, color)
        label(x + 27, 118, name, 15, SOFT)
    label(899, 159, "첫 토큰", 15, SOFT, "end")
    label(999, 159, "완료", 15, SOFT, "end")
    bound = 10 * math.ceil(max(row[-1] for row in rows) / 10)
    scale = 591 / bound
    for t in range(0, bound + 1, 10 if bound <= 90 else 20):
        x = 200 + t * scale
        rect(x, 170, 1, 313, GUIDE)
        label(x, 159, f"{t}초", 14, SOFT, "middle")
    for i, ((index, width, start, first, end), name) in enumerate(
        zip(
            rows,
            ("64개 ①", "64개 ②", "128개", "128개", "64개 ①", "64개 ②"),
            strict=True,
        )
    ):
        y = 197 + i * 49 + int(i >= 3) * 20
        if i in (0, 3):
            label(32, y + 6, "정순" if i == 0 else "역순", 17, INK, bold=True)
        label(171, y + 6, name, 17, INK, "end")
        for a, b, color in (
            (0, start, WAIT),
            (start, first, FIRST),
            (first, end, DECODE),
        ):
            if b > a:
                rect(200 + scale * a, y - 11, scale * (b - a), 22, color)
        label(899, y + 6, f"{first:.2f}초", 17, FIRST, "end", True)
        label(999, y + 6, f"{end:.2f}초", 17, DECODE, "end", True)
    rect(32, 330, 967, 1, GUIDE)
    label(
        32,
        518,
        "두 번째 64개는 앞 묶음의 출력이 모두 끝난 뒤 시작한다. 로드, 그래프 준비와 검증 시간은 제외했다.",
        16,
        SOFT,
    )
    return canvas.render()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=check.OUT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    record = ev.read(args.folder / "fixed.json")
    for name, result in (
        ("timeline.svg", draw(timeline(record))),
        ("projection.csv", project(record)),
    ):
        dest = args.folder / name
        if args.write:
            dest.write_text(result, encoding="utf-8")
        ev.check(dest.read_text(encoding="utf-8") == result, "Changed " + name)
        print("Verified", dest.name)


if __name__ == "__main__":
    main()
