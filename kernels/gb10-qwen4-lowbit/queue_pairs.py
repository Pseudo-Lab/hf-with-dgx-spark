"""Pair 50-slot queue measurements at the same task, order, slot and decode step."""

import argparse
from statistics import median

import evidence as ev
from packed_queue_plot import csv_table
from queue_access import delay

TITLES = {
    "ring-mid": "W3",
    "microscale": "P4",
    "spread4": "Spread4",
    "blend4": "Blend4",
    "channel4": "Channel4",
}
UNIFORM = ("ring-mid", "microscale")
OUT = ev.OUT.parent
CLOCKS = {"first_ns", "last_ns", "start_ns", "total_ns", "ns"}


def plan(x):
    if isinstance(x, list):
        return [plan(row) for row in x]
    if isinstance(x, dict):
        return {k: plan(v) for k, v in x.items() if k not in CLOCKS}
    return x


def matched(old, now):
    for k in (
        "profile",
        "revision",
        "cache",
        "answers",
        "inputs",
        "tiers",
        "traces",
        "capacity",
        "width",
        "full",
        "waves",
        "checked_moves",
        "runs",
    ):
        ev.check(
            ev.fingerprint(plan(now[k])) == ev.fingerprint(plan(old[k])),
            "Changed payload or schedule " + k,
        )
    return list(zip(old["runs"], now["runs"], strict=True))


def interval(before, after):
    ev.check(len(before) == len(after) > 0, "Pair count")
    values = {"requests": len(before)}
    for tag in ("first", "last"):
        saved = [
            (x[tag + "_ns"] - y[tag + "_ns"]) / 1e9
            for x, y in zip(before, after, strict=True)
        ]
        values.update(
            {
                f"{tag}_earlier": sum(s > 0 for s in saved),
                f"{tag}_tied": saved.count(0),
                f"{tag}_saved_min_s": min(saved),
                f"{tag}_saved_median_s": median(saved),
                f"{tag}_saved_max_s": max(saved),
            }
        )
    return values


def paired(profile, before, after):
    result = []
    first, second = [], []
    for direction, rows in zip(
        ("forward", "reverse"), matched(before, after), strict=True
    ):
        for task in ("kmmlu", "math"):
            a, b = [row[task] for row in rows]
            result.append(
                {
                    "profile": profile,
                    "order": direction,
                    "task": task,
                    "before_s": a["total_ns"] / 1e9,
                    "after_s": b["total_ns"] / 1e9,
                    **interval(a["items"], b["items"]),
                }
            )
            first.extend(a["items"])
            second.extend(b["items"])
    ev.check(len(first) == 900, "Expected two passes")
    result.append(
        {
            "profile": profile,
            "order": "both",
            "task": "all",
            "before_s": sum(x["before_s"] for x in result),
            "after_s": sum(x["after_s"] for x in result),
            **interval(first, second),
        }
    )
    return result


def receive(root, name, profile):
    folder = root / name
    d = ev.read(folder / (profile + ".json"))
    s = ev.read(folder / "summary.json")[profile]
    stamp = d.pop("verified")
    ev.check(
        stamp == ev.fingerprint(d) and d["width"] == 50 and d["profile"] == profile,
        "Changed measurement",
    )
    both = []
    rates = []
    for raw, stats in zip(d["runs"], s["runs"], strict=True):
        duration = sum(raw[k]["total_ns"] for k in ("kmmlu", "math")) / 1e9
        items = raw["kmmlu"]["items"] + raw["math"]["items"]
        tokens = sum(x["tokens"] for x in items)
        correct = stats["correct"]
        ev.check(
            len(items) == stats["requests"] == 450
            and stats["tokens"] == tokens
            and abs(stats["wall_seconds"] - duration) < 1e-8
            and stats["tokens"] * ev.V == s["raw_logits"]
            and abs(stats["correct_per_minute"] - 60 * correct / duration) < 1e-8,
            "Stale rate",
        )
        both.extend(items)
        rates.append((tokens, correct, duration))
    ev.check(len(rates) == 2 and rates[0][:2] == rates[1][:2], "Changed responses")
    seconds = sum(r[2] for r in rates) / 2
    t, c, _ = rates[0]
    arriving = delay(both)
    row = {
        "profile": profile,
        "experiment": name,
        "tokens": t,
        "correct": c,
        "logits": s["raw_logits"],
        "seconds": seconds,
        "tps": t / seconds,
        "cpm": 60 * c / seconds,
        "tps_forward": t / rates[0][2],
        "tps_reverse": t / rates[1][2],
        "cpm_forward": 60 * c / rates[0][2],
        "cpm_reverse": 60 * c / rates[1][2],
        "first_p50_s": arriving["first_p50_ms"] / 1e3,
        "first_p95_s": arriving["first_p95_ms"] / 1e3,
        "last_p95_s": arriving["last_p95_ms"] / 1e3,
        "prefill_ratio": s["prefill"]["speedup"],
        "setup_s": d["setup_ns"] / 1e9,
        "peak_bytes": d["peak"],
    }
    ev.check(
        abs(row["tps"] - s["tokens_per_second"]) < 1e-8
        and abs(row["cpm"] - s["correct_per_minute"]) < 1e-8,
        "Stale aggregate",
    )
    return row, d


def collect(root):
    overview = []
    pairs = []
    for name in TITLES:
        folder = "shared-queue" if name in UNIFORM else "blend-queue"
        new, now = receive(root, folder, name)
        if name in UNIFORM:
            prior, before = receive(root, "packed-queue", name)
            overview.append(prior)
            pairs.extend(paired(name, before, now))
        overview.append(new)
    return overview, pairs


def chart(rows):
    """The dot is a pooled rate, the whisker spans both request orders."""
    ink = "#102c3b"
    mute = "#486576"
    blue = "#0067b0"
    green = "#007768"
    shade = "#eef4f6"
    old = "#90602b"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="608" viewBox="0 0 1120 608" role="img" aria-labelledby="title desc">',
        '<title id="title">GB10의 50슬롯 처리량과 순서별 범위</title>',
        '<desc id="desc">같은 450문항에서 토큰 수를 초로, 정답 수를 분으로 나눴다. 두 숫자의 범위는 정순과 역순이며 신뢰 구간이 아니다. W3와 P4는 이전 설정의 합산값도 표시한다.</desc>',
        '<rect width="1120" height="608" fill="#fff"/><g font-family="Noto Sans CJK KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif">',
    ]

    def text(x, y, value, size=16, color=ink, bold=False, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{value}</text>'
        )

    def line(x, y, z, v, color=shade, w=1):
        svg.append(
            f'<path d="M{x:.2f} {y} L{z:.2f} {v}" stroke="{color}" stroke-width="{w}" fill="none" stroke-linecap="round"/>'
        )

    def dot(x, y, color, blank=False):
        svg.append(
            f'<circle cx="{x:.2f}" cy="{y}" r="6" stroke="{color}" stroke-width="2.8" fill="{"white" if blank else color}"/>'
        )

    text(32, 43, "GB10 한 대에서 처리한 토큰과 정답", 27, bold=True)
    text(
        33,
        76,
        "Qwen4-35B-A3B  ·  50슬롯  ·  450문항 × 2회  ·  32행 투영과 INT8 잔차 혼합",
        17,
        mute,
    )
    line(32, 98, 1088, 98, w=2)
    text(34, 133, "모델", 18, bold=True)
    text(190, 133, "정답", 18, bold=True, align="end")
    before = {s["profile"]: s for s in rows if s["experiment"] == "packed-queue"}
    latest = [s for s in rows if s["experiment"] != "packed-queue"]
    for i, s in enumerate(latest):
        y = 204 + 61 * i
        text(34, y + 6, TITLES[s["profile"]], 18, bold=True)
        text(190, y + 6, s["correct"], 18, align="end")
    for key, color, name, left, low, step in (
        ("tps", blue, "토큰/초", 250, 200, 10),
        ("cpm", green, "정답/분", 699, 125, 7),
    ):
        text(left, 133, name, 18, color, True)

        def scale(v, left=left, low=low, step=step):
            return left + (v - low) * 62 / step

        for i in range(6):
            num = low + step * i
            x = scale(num)
            text(x, 163, num, 14, mute, align="middle")
            line(x, 174, x, 470)
        for i, s in enumerate(latest):
            y = 204 + i * 61
            line(left, y, left + 310, y, w=2)
            if s["profile"] in before:
                dot(scale(before[s["profile"]][key]), y, old, True)
            lo, hi = sorted(scale(s[key + "_" + k]) for k in ("forward", "reverse"))
            line(lo, y, hi, y, color, 3)
            for x in (lo, hi):
                line(x, y - 8, x, y + 8, color, 2)
            dot(scale(s[key]), y, color)
            text(left + 390, y + 6, f"{s[key]:.2f}", 18, color, True, "end")
    line(32, 490, 1088, 490, w=2)
    dot(44, 521, old, True)
    text(62, 527, "W3·P4의 이전 16행 설정", 16, mute)
    line(324, 521, 370, 521, blue, 3)
    dot(347, 521, blue)
    for x in (324, 370):
        line(x, 514, x, 528, blue, 2)
    text(387, 527, "정순과 역순의 범위 · 채운 점은 두 회차의 합산 처리량", 16, mute)
    text(
        33,
        568,
        "프리필과 슬롯 이동을 포함한다. 답변 길이가 달라 초당 토큰과 분당 정답의 순위가 다를 수 있다.",
        16,
        mute,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    rows, pairs = collect(OUT)
    for k, s in (
        ("throughput.csv", csv_table(rows)),
        ("arrivals.csv", csv_table(pairs)),
        ("service.svg", chart(rows)),
    ):
        dst = OUT / "shared-queue" / k
        if a.write:
            dst.write_bytes(s.encode())
        ev.check(dst.read_bytes() == s.encode(), f"Changed {k}")
    print("Compared 1,800 paired records and five queue configurations")
