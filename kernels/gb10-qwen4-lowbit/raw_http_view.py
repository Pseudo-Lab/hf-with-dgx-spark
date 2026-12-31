"""Rebuild the uncached public comparison and count unique full-model proofs."""

import argparse
from html import escape
from pathlib import Path

import evidence as ev
import raw_http_check as run

START = "<!-- start raw HTTP table -->"
END = "<!-- end raw HTTP table -->"
SERIES = ("LocalAI 개발판", "KREW BF16 무손실", "KREW W3")
COLORS = ("#586780", "#00745D", "#2E52C5")
AXES = (
    ("aggregate_tps", "입력 포함 합계", "토큰/초 ↑"),
    ("decode_tps", "요청당 디코딩", "토큰/초 ↑"),
    ("ttft_ms", "첫 텍스트", "ms ↓"),
)


def compare(folder, summary, release):
    peer = run.peer.audit(release)
    records = {}
    for profile in (run.DENSE, run.W3):
        cells = {}
        tokens = {}
        for band in run.BANDS:
            path = run.record_name(profile, band)
            d = ev.read(folder / path)
            cells.update(summary[path]["cells"])
            for name, requests in d["proof"].items():
                for item, stamp in zip(d["inputs"][name], requests, strict=True):
                    original = tokens.setdefault(item["ids"], stamp)
                    ev.check(
                        original == stamp and stamp["tokens"] == 128,
                        "Cross-width drift or early stop",
                    )
        ev.check(
            len(tokens) == 44 and set(cells) == set(run.ORDER), "Incomplete input set"
        )
        records[profile] = (cells, tokens)
    (lossless, ref), (packed, test) = records.values()
    ev.check(ref.keys() == test.keys(), "Different exact prompts")
    results = []
    for c in run.peer.CELLS:
        key = run.peer.key(c)
        a, b = lossless[key], packed[key]
        ev.check(a["full_length"] and b["full_length"], "Unequal request lengths")
        results.append((c[0], c[1], (peer[key]["master"], a["median"], b["median"])))
    return results, {
        key: sum(ref[s][key] == test[s][key] for s in ref)
        for key in ("output", "logits", "cache")
    }


def table(results, counts):
    lines = [
        START,
        "| 동시 요청 | 입력 토큰 | 경로 | 입력 포함 합계 | 요청당 디코딩 | 첫 텍스트 ms | 합계 변화 |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    for width, n, series in results:
        for j, (name, row) in enumerate(zip(SERIES, series, strict=True)):
            t = row["aggregate_tps"]
            diff = (
                f"{100 * (t / series[0]['aggregate_tps'] - 1):+.2f}%" if j else "기준"
            )
            lines.append(
                f"| {width} | {n:,} | {name} | {t:.2f} | {row['decode_tps']:.2f} | {row['ttft_ms']:.2f} | {diff} |"
            )
    lines.extend(
        [
            "",
            f"서로 다른 입력 44개에서 BF16과 W3의 전체 생성 토큰열이 일치한 경우는 {counts['output']}개다. 모든 FP32 로짓이 일치한 경우는 {counts['logits']}개, 마지막 캐시 일곱 종류가 전부 일치한 경우는 {counts['cache']}개였다.",
            END,
        ]
    )
    return "\n".join(lines)


def chart(results):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 796" width="1180" height="796" role="img" aria-labelledby="title desc">',
        '<title id="title">DGX Spark에서 Qwen 4를 HTTP로 호출한 결과</title>',
        '<desc id="desc">행마다 입력과 동시 요청 수가 같다. 열마다 모든 행이 같은 축을 쓰며 수치는 아래 표에도 있다. 각 서버의 가중치와 출력이 다르다.</desc>',
        '<rect width="1180" height="796" fill="#fff"/>',
        '<g font-family="Noto Sans CJK KR, Apple SD Gothic Neo, sans-serif">',
    ]

    def text(x, y, s, size=17, weight=400, color="#162840", align="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}">{escape(s)}</text>'
        )

    def rect(x, y, w, h, c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}"/>')

    text(32, 48, "DGX Spark   /   Qwen 4 • 128토큰 생성", 30, 700)
    text(1148, 45, "동일한 입력  ·  캐시 재사용 없음", 18, 500, "#445571", "end")
    for j, name in enumerate(SERIES):
        off = [32, 285, 570][j]
        rect(off, 79, 18, 13, COLORS[j])
        text(off + 28, 93, name, 19, 600, COLORS[j])
    text(1148, 93, "6회 중앙값", 18, 500, "#445571", "end")
    text(32, 143, "동시 요청", 19, 700)
    text(32, 167, "입력 길이", 16, 400, "#445571")
    for i, (width, n, _) in enumerate(results):
        top = 184 + 105 * i
        rect(24, top, 1132, 1, "#D4DDE8")
        text(32, top + 47, f"{width}개", 21, 700)
        text(32, top + 74, f"{n:,}토큰", 17, 400, "#445571")
    for j, (k, label, unit) in enumerate(AXES):
        start = 190 + 324 * j
        text(start, 143, label, 19, 700)
        text(start, 167, unit, 16, 500, "#445571")
        limit = max(row[k] for _, _, group in results for row in group)
        for i, (_, _, group) in enumerate(results):
            for z, row in enumerate(group):
                top = 184 + 105 * i + 20 + z * 27
                rect(start, top, 209, 12, "#EDF1F6")
                rect(start, top, 209 * row[k] / limit, 12, COLORS[z])
                text(start + 303, top + 13, f"{row[k]:,.2f}", 17, 600, COLORS[z], "end")
    rect(24, 709, 1132, 1, "#D4DDE8")
    text(
        32,
        746,
        "LocalAI는 APEX 공개 기록이다. KREW의 두 경로는 같은 GB10 한 대에서 각각 측정했다.",
        17,
        500,
        "#354962",
    )
    text(
        32,
        775,
        "막대는 지표별로 0부터 전체 최댓값까지 같은 축을 쓴다. 가중치와 생성 문장이 달라 속도만 비교한다.",
        16,
        400,
        "#445571",
    )
    return "\n".join(parts + ["</g>", "</svg>", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=run.OUT)
    p.add_argument("--report", type=Path, default=run.OUT.parents[1] / "localai.md")
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    run.options(p)
    args = p.parse_args()
    args.bands = list(run.BANDS)
    args.profiles = list(run.PROFILES)
    summary = run.review(args)
    ev.check(ev.read(args.folder / "summary.json") == summary, "Stale raw HTTP summary")
    results, counts = compare(args.folder, summary, ev.read(args.release))
    image = args.folder / "clients.svg"
    view = chart(results)
    body = args.report.read_text()
    ev.check(
        body.count(START) == body.count(END) == 1
        and body.index(START) < body.index(END),
        "Missing table anchors",
    )
    updated = body.split(START)[0] + table(results, counts) + body.split(END)[1]
    if args.write:
        image.write_text(view)
        args.report.write_text(updated)
    ev.check(
        image.read_text() == view and args.report.read_text() == updated,
        "Stale table or plot",
    )
    print("5 conditions, 3 paths, identical outputs on unique prompts", counts)


if __name__ == "__main__":
    main()
