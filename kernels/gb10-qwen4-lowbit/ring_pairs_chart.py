"""Render W2 / W3 search and full compression times on separate scales."""

import argparse
import csv
import io

import evidence as ev
import ring_pairs_check as check
from batch128_chart import DECODE, INK, SOFT, Canvas

PREVIOUS = "#5b7492"
TRITON = "#9d5814"


def compute():
    source = ev.read(check.OUT / "sample.json")
    rows = check.report(source, ev.OUT, False)["summary.csv"]
    return {
        int(v["bits"]): v
        for v in csv.DictReader(io.StringIO(rows))
        if v["part"] == "both"
    }


def draw(data):
    canvas = Canvas(
        704,
        "40개 층의 2·3비트 가중치 압축에서 줄어든 시간",
        "각 비트에서 80개 행렬을 측정했다. 위쪽은 세 가지 경로 탐색 커널의 GPU 시간이다. 아래쪽은 기존과 새 방식으로 가중치 한 행렬을 압축한 시간의 합이다.",
    )
    label, rect = canvas.text, canvas.rect
    label(
        32,
        78,
        "Qwen4-35B-A3B   /   GB10 한 대   /   비트당 80개 행렬   /   행렬별 중앙값의 합계(ms)",
        16,
        SOFT,
    )
    for x, title, color in [
        (32, "이전 CUDA Rust", PREVIOUS),
        (240, "가장 빠른 Triton", TRITON),
        (463, "두 경로를 함께 처리하는 CUDA Rust", DECODE),
    ]:
        rect(x, 104, 16, 16, color)
        label(x + 25, 118, title, 16, INK)

    def bars(x, y, series, limit):
        for i, (key, scale, color) in enumerate(series):
            v = float(row[key]) / scale
            w = 340 * v / limit
            ev.check(0 < w <= 340, "Bar outside scale")
            top = y + i * 34
            rect(x, top, w, 23, color)
            label(x + w + 9, top + 18, f"{v:,.2f}", 15, color, bold=True)

    def header(x, y, title):
        label(x, y, title, 19, INK, bold=True)
        rect(x, y + 13, 463, 1, "#cddbe5")

    label(32, 174, "경로 탐색 커널  ·  0~350ms", 20, bold=True)
    label(1000, 174, "각 행렬에 맞춰 고른 Triton과 비교", 15, SOFT, "end")
    for bits, x in ((2, 32), (3, 542)):
        row = data[bits]
        header(x, 215, f"{bits}비트")
        bars(
            x,
            242,
            [
                ("rust_us", 1000, PREVIOUS),
                ("triton_us", 1000, TRITON),
                ("pairs_us", 1000, DECODE),
            ],
            350,
        )
        ratio = float(row["vs_triton"])
        label(
            x,
            373,
            f"Triton 대비 {ratio:.2f}배    ·    {row['beat_triton']} / 80개에서 단축",
            17,
            DECODE,
            bold=True,
        )
    rect(22, 400, 996, 218, "#f2f6f9")
    label(32, 434, "행렬 압축 전체  ·  0~2,400ms", 20, bold=True)
    label(
        1000,
        434,
        "스케일 탐색과 저장까지 포함해 이전 CUDA Rust와 비교",
        15,
        SOFT,
        "end",
    )
    for bits, x in ((2, 32), (3, 542)):
        row = data[bits]
        header(x, 471, f"{bits}비트")
        bars(
            x, 496, [("pack_rust_ms", 1, PREVIOUS), ("pack_pairs_ms", 1, DECODE)], 2400
        )
        pct = 100 * (1 - 1 / float(row["pack_speedup"]))
        label(
            x,
            594,
            f"전체 시간 {pct:.2f}% 감소    ·    {row['pack_wins']} / 80개에서 단축",
            17,
            DECODE,
            bold=True,
        )
    label(
        32,
        653,
        "탐색 시간은 CUDA 이벤트로, 행렬 압축은 GPU 동기화까지 호스트 시계로 측정했습니다.",
        15,
        SOFT,
    )
    label(
        32,
        678,
        "층마다 전문가 한 명의 두 행렬을 비교했습니다. 토큰 생성 시간은 포함하지 않습니다.",
        15,
        SOFT,
    )
    return canvas.render()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    dest = check.OUT / "times.svg"
    expected = draw(compute())
    if args.write:
        dest.write_text(expected, encoding="utf-8")
    ev.check(
        dest.read_text(encoding="utf-8") == expected, "Stale W2/W3 conversion chart"
    )
    print("Checked both W2 / W3 time scales")
