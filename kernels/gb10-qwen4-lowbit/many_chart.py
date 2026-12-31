"""Rebuild the static request timeline using only validated GB10 records."""

import argparse
import csv
import io
from html import escape
from pathlib import Path

import evidence as ev
import many_check as check

INK = "#153347"
GRAY = "#466273"
MUTED = "#DDE7EB"
FIRST = "#176D70"
REST = "#2A629E"


def fixed_times(rows, label):
    group = [row for row in rows if row["method"] == label]
    ev.check(len(group) == 2, "Expected two timed passes")
    samples = [x for run in group for x in run["timed"]]
    first = sum(x["ttft_ms"] for x in samples) / 2000
    end = sum(x["total_ms"] for x in samples) / 2000
    ev.check(end > first > 0, "Invalid group times")
    return first, end


def useful(rows):
    result = []
    for i, row in enumerate(rows):
        lengths = row["lengths"]
        start = row["first_ns"] / 1e9
        last = row["last_ns"] / 1e9
        valid = sum(n - 1 for n in lengths)
        total = len(lengths) * (max(lengths) - 1)
        ev.check(
            0 < valid <= total == row["screened"] and 0 < start < last,
            "Bad static tail",
        )
        result.append(
            {
                "group": i + 1,
                "task": "kmmlu" if row["requests"][0] < 250 else "math",
                "requests": len(lengths),
                "tokens": sum(lengths),
                "max_generated": max(lengths),
                "first_s": start,
                "last_s": last,
                "total_s": row["total_ns"] / 1e9,
                "useful": valid,
                "computed": total,
                "discarded": total - valid,
                "share": valid / total,
            }
        )
    return result


def draw(stats, rows, bars):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="822" viewBox="0 0 980 822" role="img" aria-labelledby="title desc">',
        '<title id="title">GB10의 고정 배치 처리 시간과 자연 종료 후 버려지는 계산</title>',
        '<desc id="desc">64개 독립 질의에서 첫 토큰을 기다린 시간의 합과 이후의 시간을 분리했다. 아래는 자연 종료 450건에서 실제 디코딩한 위치 중 사용한 비율이다.</desc>',
        '<rect width="980" height="822" fill="#FFFFFF"/>',
        '<g font-family="Noto Sans CJK KR, Malgun Gothic, Apple SD Gothic Neo, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def label(x, y, text, size=15, bold=500, side="start", color=INK):
        out.append(
            f'<text x="{x:.1f}" y="{y}" text-anchor="{side}" fill="{color}" font-weight="{bold}" font-size="{size}">{escape(text)}</text>'
        )

    def bar(x, y, w, h, c):
        out.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}"/>'
        )

    label(30, 42, "고정 길이  ·  64개 요청이 모두 끝나기까지", 23, 700)
    label(
        30,
        73,
        "GB10 한 대, 요청당 64토큰, 정순·역순 2회 평균. 첫 토큰 대기는 묶음별 시간을 합산했다.",
        15,
        400,
        color=GRAY,
    )
    bar(31, 94, 15, 15, FIRST)
    label(54, 107, "첫 토큰까지", 14)
    bar(175, 94, 15, 15, REST)
    label(198, 107, "그 뒤 반환까지", 14)
    label(821, 107, "합계(초)", 14, 500, "end", GRAY)
    label(951, 107, "전체 토큰/초", 14, 500, "end", GRAY)
    values = {k: fixed_times(rows, k) for k in "ABDC"}
    factor = 518 / max(t for _, t in values.values())
    for i, (k, name) in enumerate(
        zip(
            "ABDC",
            [
                "A   16개씩 4묶음",
                "B   32개씩 2묶음",
                "D   64개 · 전문가 16",
                "C   64개 · 전문가 64",
            ],
            strict=True,
        )
    ):
        y = 132 + 47 * i
        a, t = values[k]
        label(30, y + 22, name, 16, 700 if k == "C" else 500)
        for left, right, c in ((0, a, FIRST), (a, t, REST)):
            x = 213 + left * factor
            width = (right - left) * factor
            bar(x, y, width, 33, c)
            if width > 58:
                label(
                    x + width / 2,
                    y + 23,
                    f"{right - left:.2f}",
                    15,
                    600,
                    "middle",
                    "white",
                )
        label(821, y + 22, f"{t:.2f}", 16, 600, "end")
        label(951, y + 22, f"{stats[k]['total']['wall_tok_s']:.2f}", 16, 600, "end")
    label(
        30,
        339,
        "C와 D의 차이는 같은 전문가의 가중치 읽기를 함께 배정하는 범위다. 두 조건 모두 요청은 64개씩 처리했다.",
        14,
        400,
        color=GRAY,
    )
    bar(30, 360, 920, 1, MUTED)
    label(30, 402, "자연 종료  ·  450개 답변의 디코딩 위치", 23, 700)
    label(
        30,
        433,
        "첫 토큰을 제외했다. 한 묶음에서 다른 요청이 계속되면 완료된 슬롯도 계산한 뒤 출력을 버린다.",
        15,
        400,
        color=GRAY,
    )
    bar(31, 453, 15, 15, FIRST)
    label(54, 466, "사용", 14)
    bar(130, 453, 15, 15, MUTED)
    label(153, 466, "폐기", 14)
    label(591, 466, "사용 비율", 14, 500, "end", GRAY)
    label(807, 466, "사용 / 전체 위치", 14, 500, "end", GRAY)
    label(951, 466, "처리 시간(초)", 14, 500, "end", GRAY)
    for i, row in enumerate(bars):
        y = 486 + 34 * i + (i >= 4) * 9
        name = "객관식" if row["task"] == "kmmlu" else "산술"
        label(30, y + 18, f"{i + 1}    {name}   {row['requests']}개", 15)
        bar(213, y, 294, 24, MUTED)
        bar(213, y, 294 * row["share"], 24, FIRST)
        label(591, y + 18, f"{row['share'] * 100:.1f}%", 15, 600, "end")
        label(807, y + 18, f"{row['useful']:,} / {row['computed']:,}", 15, 500, "end")
        label(951, y + 18, f"{row['total_s']:.2f}", 15, 500, "end")
    label(
        30,
        796,
        "사용 비율은 유효 토큰 수를 실행한 디코딩 위치 수로 나눈 값이다. 오른쪽 처리 시간에는 첫 토큰 대기가 포함된다.",
        14,
        400,
        color=GRAY,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


def export(folder, records, holdout, git, write):
    refs = check.controls(records, holdout, git)
    native = ev.read(folder / "reference.json")
    fixed = ev.read(folder / "fixed.json")
    natural = ev.read(folder / "natural.json")
    stats = check.validate(fixed, native, *refs, git=git)["summary"]
    measured = check.natural(natural, native, *refs, git=git)["all"]
    bars = useful(natural["runs"])
    ev.check(
        sum(b["useful"] for b in bars) == measured["useful_positions"]
        and sum(b["computed"] for b in bars) == measured["executed_positions"],
        "Mismatched tails",
    )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(bars[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(bars)
    for name, content in [
        ("timeline.csv", buf.getvalue()),
        ("timeline.svg", draw(stats, fixed["runs"], bars)),
    ]:
        path = folder / name
        if write:
            path.write_text(content, encoding="utf-8")
        ev.check(content == path.read_text(encoding="utf-8"), "Outdated " + name)
    print(len(stats), "fixed configurations", len(bars), "natural groups")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=check.OUT)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--holdout", type=Path, default=ev.OUT.parent / "holdout")
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    a = cli.parse_args()
    export(a.folder, a.records, a.holdout, a.git, a.write)
