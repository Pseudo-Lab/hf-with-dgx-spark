"""Rebuild per-layer routing and projection comparisons for the last GB10 decode step."""

import argparse
import csv
import io
import math
from pathlib import Path

import batch128_check as check
import evidence as ev
from batch128_chart import DECODE, GUIDE, INK, SOFT, Canvas

OLD = "#6583a6"
FIELDS = ("layer", "jobs8", "jobs32", "us8", "us32", "speedup")


def results(folder, controls):
    experiment = ev.read(folder / "tiles128.json")
    previous = ev.read(controls / "reference.json")
    latest = ev.read(folder / "reference.json")
    fixed = previous["fixed"] + latest["fixed"]
    ev.check(len(fixed) == 128, "Expected all 128 serial traces")
    return check.projection_summary(experiment["probe"], fixed)


def table(stats):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(stats["layers"])
    return buf.getvalue()


def draw(stats):
    canvas = Canvas(
        740,
        "64번째 토큰을 고를 때 40개 층에서 줄어든 작업",
        "128개 요청의 마지막 디코딩 단계에서 같은 입력으로 측정한 전문가별 작업 수와 "
        "CUDA 실행 시간이다. 색상별 막대 왼쪽은 8개, 오른쪽은 32개 공유다.",
    )
    label, rect = canvas.text, canvas.rect
    label(
        32,
        79,
        "Qwen4-35B-A3B   /   GB10 한 대   /   층마다 128개 위치에서 전문가 1,024회 선택",
        16,
        SOFT,
    )
    for at, color, title in (
        (32, OLD, "최대 8개 공유"),
        (214, DECODE, "최대 32개 공유"),
    ):
        rect(at, 105, 18, 15, color)
        label(at + 27, 118, title, 16, INK)
    label(
        1000,
        118,
        f"새 커널이 더 빨랐던 층    {stats['faster']} / 40",
        17,
        DECODE,
        "end",
        True,
    )
    for title, metric, div, quantum, unit, top in (
        ("전문가 작업 수", "jobs", 1, 100, "개", 196),
        ("배정과 두 투영의 GPU 시간", "us", 1000, 1, "ms", 460),
    ):
        a, b = (stats[metric + key] / div for key in ("8", "32"))
        label(32, top - 23, title, 19, INK, bold=True)
        totals = f"{a:,.0f} → {b:,.0f}" if metric == "jobs" else f"{a:.2f} → {b:.2f}"
        label(
            999,
            top - 23,
            f"40층 합계    {totals}{unit}    ({100 * (b / a - 1):+.1f}%)",
            17,
            INK,
            "end",
            True,
        )
        values = [
            [row[metric + key] / div for key in ("8", "32")] for row in stats["layers"]
        ]
        bound = quantum * math.ceil(max(max(pair) for pair in values) / quantum)
        h = 155
        scale = h / bound
        for t in range(
            0, bound + 1, quantum * max(1, math.ceil(bound / (quantum * 5)))
        ):
            y = top + h - t * scale
            label(65, y + 5, t, 14, SOFT, "end")
            rect(75, y, 925, 1, GUIDE)
        for j, pair in enumerate(values):
            x = 86 + j * 23.1
            for delta, value, color in zip((-8, 1), pair, (OLD, DECODE), strict=True):
                rect(x + delta, top + h - value * scale, 7, value * scale, color)
            if not j % 4 or j == 39:
                label(x, top + h + 25, f"{j}층", 14, SOFT, "middle")
    label(
        33,
        685,
        "층마다 CUDA 그래프를 교차 재생한 중앙값이다. 두 투영의 입력은 실제 호출에서 따로 보관했다.",
        16,
        SOFT,
    )
    label(
        33,
        714,
        "라우터와 활성화 등 다른 연산을 제외했다. 전체 모델의 디코딩 시간은 별도 표에서 확인할 수 있다.",
        16,
        SOFT,
    )
    return canvas.render()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, nargs="?", default=check.OUT)
    cli.add_argument("--many", type=Path, default=check.many.OUT)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    stats = results(args.out, args.many)
    for file, value in (("layers.csv", table(stats)), ("layers.svg", draw(stats))):
        path = args.out / file
        if args.write:
            path.write_text(value, encoding="utf-8")
        ev.check(path.read_text(encoding="utf-8") == value, "Changed " + file)
        print("Verified", file)


if __name__ == "__main__":
    main()
