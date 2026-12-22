"""Rebuild the fixed-cohort HTTP results, including pauses between pieces of text."""

import argparse
from html import escape
from itertools import pairwise
from pathlib import Path
from statistics import median

import cohort_check as run
import evidence as ev

START = "<!-- start MTP HTTP table -->"
END = "<!-- end MTP HTTP table -->"
MODES = ("greedy", "mtp")
LABELS = ("기존 동시 처리", "MTP 동시 검증")
COLORS = ("#647389", "#006957")
METRICS = (
    ("aggregate_tps", "입력 포함 합계", "토큰/초 ↑"),
    ("decode_tps", "요청당 디코딩", "토큰/초 ↑"),
    ("p95", "텍스트 간격 p95", "ms ↓"),
)


def pauses(passes, mode):
    gaps = []
    for entry in passes:
        if entry["mode"] != mode:
            continue
        for burst in entry["runs"][1:]:
            for client in burst["clients"]:
                gaps.extend((b - a) / 1e6 for a, b in pairwise(client["chunks"]))
    gaps.sort()
    ev.check(gaps and gaps[0] >= 0, "Missing or invalid text intervals")
    return gaps[(95 * len(gaps) - 1) // 100], gaps[-1]


def handoff(passes, mode):
    # Clients retain their input order, checked by raw_http_check.burst.
    groups = []
    for start in (0, 4):
        items = [
            c["chunks"]
            for arm in passes
            if arm["mode"] == mode
            for r in arm["runs"][1:]
            for c in r["clients"][start : start + 4]
        ]
        ev.check(
            len(items) == 24 and all(len(p) >= 3 for p in items),
            "Expected two complete four-request admissions",
        )
        first = median(row[0] for row in items)
        second = median(row[1] - row[0] for row in items)
        worst = max(row[1] - row[0] for row in items)
        later = max(b - a for row in items for a, b in pairwise(row[1:]))
        groups.append([t / 1e6 for t in (first, second, worst, later)])
    return groups


def records(args):
    for profile in run.PROFILES:
        release, anchor = run.anchors(args, profile)
        saved = ev.read(args.folder / f"{profile}-summary.json")
        for cell in run.base.members("many"):
            n = cell[0]
            d = ev.read(args.folder / run.filename(profile, n))
            stats = run.audit(d, args, profile, cell, release, anchor)
            ev.check(stats == saved[str(n)], "Stale MTP HTTP summary")
            rows = []
            for mode in MODES:
                s = stats[mode]
                p95, worst = pauses(d["passes"], mode)
                ev.check(
                    s["full_length"] and s["worst_gap_ms"] == worst,
                    "Not a complete 128-token comparison",
                )
                rows.append(s["median"] | {"p95": p95, "worst": worst})
            tag = "W3" if profile == run.base.W3 else "BF16"
            if n == 8:
                stats["handoff"] = {k: handoff(d["passes"], k) for k in MODES}
            yield tag, n, stats, rows


def table(data):
    lines = [
        START,
        "",
        "| 가중치 | 동시 요청 | 방식 | 합계 토큰/초 | 요청당 토큰/초 | 첫 텍스트 ms | 간격 p95 ms | 최대 간격 ms |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for tag, n, _, rows in data:
        for mode, s in zip(("기존", f"MTP{run.DEPTH[n]}"), rows, strict=True):
            values = " | ".join(f"{s[k]:.2f}" for k in (*run.base.KEYS, "p95", "worst"))
            lines.append(f"| {tag} | {n} | {mode} | {values} |")
    lines.extend(
        [
            "",
            "| 가중치 | 동시 요청 | 합계 변화 | 같은 입력 6쌍의 변화 범위 | 빨라진 쌍 | 검증 횟수 | 검증당 토큰/슬롯 | 종료 후 빈 슬롯 비율 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tag, n, s, _ in data:
        t = s["steps"]
        change = s["ratios"]["aggregate_tps"] - 1
        pairs = [v - 1 for v in s["paired"]["aggregate_tps"]]
        ev.check(len(pairs) == 6, "Expected six matched HTTP bursts")
        empty = t["inactive"] / (t["replays"] * n)
        lines.append(
            f"| {tag} | {n} | {change:+.2%} | {min(pairs):+.2%} ~ {max(pairs):+.2%} | {sum(x > 0 for x in pairs)}/6 | {t['replays']} | {t['useful_per_slot']:.3f} | {empty:.2%} |"
        )
    lines.extend(
        [
            "",
            "### 여덟 요청 중 처음 네 요청에서 두 번째 텍스트가 늦는 이유",
            "",
            "512토큰씩 네 건을 묶어 먼저 처리하고 첫 토큰을 보낸다. 뒤의 네 건까지 첫 토큰을 만들고 나서야 여덟 건을 함께 디코딩한다. 아래는 처리 순서대로 네 건씩 나눠 각 24개 응답을 본 결과다. 첫 두 시간은 요청별 값의 중앙값이다. 뒤쪽 최대 간격은 첫 조각에서 두 번째 조각까지의 시간만 제외하고 구했다.",
            "",
            "| 가중치 | 방식 | 요청 순서 | 첫 텍스트 ms | 첫째→둘째 ms | 첫째→둘째 최대 ms | 이후 최대 ms |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for tag, n, stats, _ in data:
        if n != 8:
            continue
        for mode, label in zip(MODES, ("기존", "MTP1"), strict=True):
            for order, row in zip(("1~4", "5~8"), stats["handoff"][mode], strict=True):
                values = " | ".join(f"{t:.2f}" for t in row)
                lines.append(f"| {tag} | {label} | {order} | {values} |")
    return "\n".join([*lines, "", END])


def chart(data):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 662" width="1180" height="662" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen 4 동시 요청에서 MTP 검증의 효과</title>',
        '<desc id="desc">행마다 같은 가중치와 같은 요청으로 두 방식을 비교한다. 막대는 0부터 시작하며 열 안에서 축을 공유한다. 아래 표에 각 값이 있다.</desc>',
        '<rect width="1180" height="662" fill="#fff"/>',
        '<g font-family="Noto Sans CJK KR, Apple SD Gothic Neo, sans-serif">',
    ]

    def text(x, y, s, size=17, weight=400, color="#182F4A", anchor="start"):
        parts.append(
            f'<text x="{x:.2f}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def rect(x, y, w, h, c):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{min(h / 2, 3)}" fill="{c}"/>'
        )

    text(34, 51, "Qwen 4   /   여러 요청의 다음 토큰을 함께 검증할 때", 29, 700)
    text(1146, 48, "DGX Spark 한 대   ·   HTTP", 18, 500, "#425572", "end")
    for j, name in enumerate(LABELS):
        x = 36 + j * 210
        rect(x, 83, 22, 14, COLORS[j])
        text(x + 31, 97, name, 18, 600, COLORS[j])
    text(1146, 97, "입력 512토큰   ·   요청당 128토큰 생성", 18, 500, "#425572", "end")
    text(34, 151, "가중치", 18, 600)
    text(34, 177, "동시 요청", 16, 400, "#425572")
    for k, (key, name, units) in enumerate(METRICS):
        x = 200 + k * 326
        text(x, 151, name, 19, 700)
        text(x, 177, units, 16, 400, "#425572")
        scale = 224 / max(row[key] for *_, rows in data for row in rows)
        for i, (tag, n, _, rows) in enumerate(data):
            top = 194 + 101 * i
            if k == 0:
                rect(30, top, 1120, 1, "#D3DDE6")
                text(34, top + 44, tag, 22, 700)
                text(34, top + 72, f"{n}개  ·  MTP{run.DEPTH[n]}", 17, 500, "#425572")
            for j, row in enumerate(rows):
                val = row[key]
                length = val * scale
                y = top + 24 + 33 * j
                rect(x, y, length, 18, COLORS[j])
                text(x + length + 10, y + 16, f"{val:.2f}", 18, 650, COLORS[j])
    rect(30, 598, 1120, 1, "#D3DDE6")
    text(
        34,
        636,
        "처리량은 6회 중앙값입니다. 텍스트 간격은 각 요청에서 연속으로 받은 두 텍스트 조각의 시간 차입니다.",
        17,
        400,
        "#425572",
    )
    return "\n".join([*parts, "</g>", "</svg>", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=run.OUT)
    p.add_argument("--report", type=Path, default=run.OUT.parents[1] / "localai.md")
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    run.options(p)
    args = p.parse_args()
    data = list(records(args))
    image = args.folder / "clients.svg"
    body = args.report.read_text()
    ev.check(
        body.count(START) == body.count(END) == 1
        and body.index(START) < body.index(END),
        "Missing MTP table",
    )
    markdown = body.split(START)[0] + table(data) + body.split(END)[1]
    picture = chart(data)
    if args.write:
        image.write_text(picture)
        args.report.write_text(markdown)
    ev.check(
        image.read_text() == picture and args.report.read_text() == markdown,
        "Stale MTP chart or table",
    )
    print("four conditions, paired time ratios and nonempty text intervals")


if __name__ == "__main__":
    main()
