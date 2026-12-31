"""Reconstruct completions for each of the four independently timed queues.

Compare paired prompts with matching submission order. An admission to a
static group and the CPU start of a replacement prefill are different
events. Split latency only at the first token visible on the host.
"""

import argparse
import csv
import io
from collections import Counter
from html import escape
from math import ceil
from pathlib import Path

import drain_check as drain
import evidence as ev
import refill_check as check


def summary(items, labels):
    n = len(items)
    ev.check(n and len({i["position"] for i in items}) == n, "Duplicate or empty queue")
    for item in items:
        i = item["position"]
        f, t = item["first_ns"], item["last_ns"]
        ev.check(
            type(i) is int
            and 0 <= i < len(labels)
            and type(labels[i]["correct"]) is bool
            and type(f) is type(t) is int
            and 0 < f <= t,
            "Missing event or label",
        )
    first = [i["first_ns"] for i in items]
    last = [i["last_ns"] for i in items]
    correct = [i["last_ns"] for i in items if labels[i["position"]]["correct"]]
    # The integral of the unfinished request count is the sum of last_ns.
    # A response with one token contributes zero after the first token.
    result = {
        "requests": n,
        "correct": len(correct),
        "mean_first_s": sum(first) / (n * 1e9),
        "mean_remainder_s": (sum(last) - sum(first)) / (n * 1e9),
        "mean_last_s": sum(last) / (n * 1e9),
    }
    for key, values in [("last", last), ("correct", correct)]:
        for p in (50, 90, 95, 100):
            result[f"{key}_s_p{p}"] = (
                check.percentile(values, p / 100) / 1e9 if values else None
            )
    return result


def pairs(base, changed):
    ev.check(
        len({i["position"] for i in base}) == len(base)
        and [i["position"] for i in base] == [i["position"] for i in changed]
        and base,
        "Unpaired submission order",
    )
    n = len(base)
    deltas = [
        (a["first_ns"] - b["first_ns"], a["last_ns"] - b["last_ns"])
        for a, b in zip(base, changed, strict=True)
    ]
    first, last = map(sum, zip(*deltas))
    return {
        "requests": n,
        "first_earlier": sum(f > 0 for f, _ in deltas),
        "last_earlier": sum(t > 0 for _, t in deltas),
        "last_tied": sum(t == 0 for _, t in deltas),
        "first_earlier_last_later": sum(f > 0 and t < 0 for f, t in deltas),
        "first_later_last_earlier": sum(f < 0 and t > 0 for f, t in deltas),
        "mean_first_saved_s": first / (n * 1e9),
        "mean_remainder_saved_s": (last - first) / (n * 1e9),
        "mean_last_saved_s": last / (n * 1e9),
    }


def stairs(items, bound, x, y, width, h):
    times = Counter(i["last_ns"] for i in items)
    ev.check(
        times and 0 < min(times) and max(times) <= bound, "Invalid completion axis"
    )
    done = 0
    line = [f"M{x},{y}"]
    for t, count in sorted(times.items()):
        done += count
        line.append(f"H{x + width * t / bound:.2f}V{y - h * done / len(items):.2f}")
    return "".join(line)


def draw(data, idle, compact=False):
    ink, note, prior, new = "#132E42", "#405E73", "#AD501B", "#006D68"
    old_name, new_name = (
        ("빈 행도 계산", "끝난 행의 전문가 생략")
        if idle
        else ("고정 묶음", "빈자리에 바로 배정")
    )
    title = (
        "전문가 연산을 건너뛸 때의 응답 완료 시점"
        if idle
        else "슬롯을 다시 쓸 때의 응답 완료 시점"
    )
    pair = "DC"
    if compact:
        pair = "AB"
        old_name, new_name = "폭 50 유지", "남은 요청에 맞춰 축소"
        title = "대기열 끝에서 폭을 줄일 때의 응답 완료 시점"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="810" viewBox="0 0 1140 810" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">시작 후 각 시점까지 완료된 응답 수를 {old_name}과 {new_name}에서 비교한다. 위쪽은 객관식, 아래쪽은 수학이다. 같은 과제의 두 순서에서 시간축은 같다.</desc>',
        '<rect width="1140" height="810" fill="#FAFCFD"/>',
        '<g font-family="DejaVu Sans, Noto Sans CJK KR, Apple SD Gothic Neo, sans-serif">',
    ]

    def text(x, y, s, color=ink, size=16, align="start", bold=False):
        svg.append(
            f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" text-anchor="{align}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>'
        )

    def line(x, y, a, b, color, thickness=1, pattern=""):
        svg.append(
            f'<path d="M{x:g},{y:g}L{a:g},{b:g}" fill="none" stroke="{color}" stroke-width="{thickness}"{pattern}/>'
        )

    text(34, 44, title, size=27, bold=True)
    text(
        34,
        78,
        "GB10 한 대  ·  50개 슬롯  ·  과제별로 모두 제출한 순간부터 경과한 초",
        note,
        17,
    )
    dash = ' stroke-dasharray="7 3"'
    for x, name, color, pattern in [
        (712, old_name, prior, dash),
        (878, new_name, new, ""),
    ]:
        line(x, 70, x + 32, 70, color, 4, pattern)
        text(x + 40, 76, name, color, 16, bold=True)
    for x, label in [(313, "원래 순서"), (854, "역순")]:
        text(x, 125, label, size=19, align="middle", bold=True)
    w, h = 455, 194
    for r, (split, label) in enumerate((("kmmlu", "객관식"), ("math", "수학"))):
        y = 364 + 299 * r
        tmax = max(
            i["last_ns"]
            for order in ("original", "reverse")
            for key in pair
            for i in data[key, split, order]
        )
        bound = ceil(tmax / 4e9) * 4 * 10**9
        for x, order in [(87, "original"), (628, "reverse")]:
            a, b = [data[k, split, order] for k in pair]
            n = len(a)
            text(x, y - h - 12, f"{label}  ·  완료한 응답 수", note, 15)
            ev.check(n == len(b) and n > 0, "Incomplete graph")
            for j in range(5):
                xx = x + w * j / 4
                line(xx, y - h, xx, y, "#E1EBEF")
                text(xx, y + 23, str((bound // 10**9) * j // 4), note, 15, "middle")
            for j in range(6):
                yy = y - h * j / 5
                text(x - 12, yy + 5, round(n * j / 5), note, 15, "end")
                line(x, yy, x + w, yy, "#BACED6" if j == 0 else "#D5E3E8")
            for items, color, pattern in [(a, prior, dash), (b, new, "")]:
                d = stairs(items, bound, x, y, w, h)
                svg.append(
                    f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.8"{pattern}/>'
                )
            earlier = pairs(a, b)["last_earlier"]
            text(
                x,
                y + 50,
                f"변경 후 더 일찍 완료한 응답   {earlier} / {n}",
                new,
                16,
                bold=True,
            )
    line(34, 740, 1106, 740, "#BACED6")
    text(
        34,
        771,
        "위쪽에 있는 선이 같은 시각에 더 많은 응답을 마쳤다. 선은 마지막 요청의 토큰 ID를 받은 시점에서 끝난다.",
        note,
        16,
    )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


def table(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def outputs(data, labels, *, idle, compact=False):
    ev.check(not (idle and compact), "Incompatible queue comparisons")
    methods = "AB" if compact else check.METHODS
    order = drain.ORDER if compact else check.ORDER
    ev.check(
        "".join(r["method"] for r in data["runs"]) == order, "Unexpected queue schedule"
    )
    half = len(order) // 2
    timed = {
        (r["method"], split, "original" if r["step"] < half else "reverse"): segment[
            "items"
        ]
        for r in data["runs"]
        for split, segment in r["times"].items()
    }
    stats, changes = [], []
    for split in check.SPLITS:
        for order in ("original", "reverse"):
            for key in methods:
                stats.append(
                    dict(
                        split=split,
                        order=order,
                        method=key,
                        **summary(timed[key, split, order], labels),
                    )
                )
            for a, b in ("AB",) if compact else ("DC", "AB"):
                changes.append(
                    dict(
                        split=split,
                        order=order,
                        change=a + b,
                        **pairs(timed[a, split, order], timed[b, split, order]),
                    )
                )
    return {
        "progress.csv": table(stats),
        "latency-change.csv": table(changes),
        "progress.svg": draw(timed, idle, compact),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--holdout", type=Path, default=check.final_summary.DEST)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--idle", action="store_true")
    mode.add_argument("--compact-tail", action="store_true")
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    folder = a.folder or check.OUT
    if not a.folder and (a.idle or a.compact_tail):
        folder = folder.parent / ("idle" if a.idle else "drain")
    refs = check.many.controls(a.records, a.holdout, a.git)
    data = ev.read(folder / "runs.json")
    if a.compact_tail:
        drain.validate(data, *refs, git=a.git)
    else:
        check.validate(data, *refs, git=a.git, idle=a.idle)
    for name, text in outputs(
        data, refs[-1]["results"], idle=a.idle, compact=a.compact_tail
    ).items():
        path = folder / name
        if a.write:
            path.write_text(text)
        ev.check(path.read_text() == text, "Stale queue diagnostic " + name)
        print("checked", name)


if __name__ == "__main__":
    main()
