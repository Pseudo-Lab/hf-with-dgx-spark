"""Account for waiting time separately from work after a prompt starts on GB10."""

import argparse
from html import escape
from statistics import mean

import evidence as ev
import packed_queue_check as queue
from packed_queue_plot import csv_table

NAMES = {"spread4": "Spread4", "blend4": "Blend4", "channel4": "Channel4"}


def delay(items):
    """Durations from submission, immediate prefill start, and wave completion."""
    values = {"start": [], "first": [], "start_to_first": [], "last": []}
    for row in items:
        a, b, c = [row[k + "_ns"] for k in ("start", "first", "last")]
        ev.check(
            all(type(v) is int for v in (a, b, c)) and 0 <= a <= b <= c, "Bad timing"
        )
        for key, value in zip(values, (a, b, b - a, c), strict=True):
            values[key].append(value)
    out = {"requests": len(items)}
    for key, ns in values.items():
        out[key + "_mean_ms"] = mean(ns) / 1e6
        for pct in (50, 95):
            out[f"{key}_p{pct}_ms"] = queue.fifo.percentile(ns, pct / 100) / 1e6
    out["before_start_fraction"] = sum(values["start"]) / sum(values["first"])
    out["first_by_5s"] = sum(t <= 5_000_000_000 for t in values["first"])
    return out


def collect(root, records):
    refs = {}
    for name in ("blend4", "channel4"):
        refs.update(ev.read(root / name / "summary.json"))
    summary = ev.read(records / "summary.json")
    rows = []
    groups = []
    for profile in queue.MIXED:
        data = ev.read(records / (profile + ".json"))
        signature = data.pop("verified")
        ev.check(
            signature == ev.fingerprint(data) and data["profile"] == profile,
            "Stale run",
        )
        measured = summary[profile]
        ref = refs[profile]
        prior = ref["speed"]["rates"]["all"]
        agree = ref["compared_with"]["original"]["all"]
        ev.check(
            measured["raw_logits"] == prior["tokens"] * ev.V == ref["speed"]["logits"]
            and prior["correct"] == agree["correct"]
            and prior["questions"] == 450,
            "Wrong control",
        )
        both = []
        total = 0
        for name, run, stats in zip(
            ("forward", "reverse"), data["runs"], measured["runs"], strict=True
        ):
            joined = []
            for split in ("kmmlu", "math"):
                batch = run[split]["items"]
                joined.extend(batch)
                total += run[split]["total_ns"]
                groups.append(
                    dict(profile=profile, order=name, task=split, **delay(batch))
                )
            pooled = delay(joined)
            ev.check(
                len(joined) == stats["requests"] == 450
                and stats["correct"] == prior["correct"]
                and sum(t["tokens"] for t in joined)
                == stats["tokens"]
                == prior["tokens"]
                and all(
                    abs(pooled[f"{k}_p{p}_ms"] - stats[f"{k}_ms_p{p}"]) < 1e-6
                    for k in ("first", "last")
                    for p in (50, 95)
                ),
                "Arrival times disagree",
            )
            groups.append(dict(profile=profile, order=name, task="all", **pooled))
            both.extend(joined)
        dt = total / 2e9
        ev.check(abs(dt - measured["mean_wall_seconds"]) < 1e-8, "Stale duration")
        rows.append(
            dict(
                profile=profile,
                bpw=ref["storage"]["model_bpw"],
                same_as_bf16=agree["same_ids"],
                correct=prior["correct"],
                tokens=prior["tokens"],
                checked_logits=measured["raw_logits"],
                serial_seconds=prior["wall_seconds"],
                serial_tok_s=prior["wall_tok_s"],
                serial_correct_min=prior["correct_per_minute"],
                queue_seconds=dt,
                queue_tok_s=prior["tokens"] / dt,
                queue_correct_min=prior["correct"] * 60 / dt,
                rate_ratio=prior["wall_seconds"] / dt,
                setup_s=data["setup_ns"] / 1e9,
                peak_bytes=data["peak"],
                **delay(both),
            )
        )
    return rows, groups


def chart(rows):
    ink, gray, blue, green, shade = (
        "#122e41",
        "#486073",
        "#2167aa",
        "#007265",
        "#e8f0f4",
    )
    width, height = 1096, 604
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="title desc">',
        '<title id="title">GB10의 혼합 정밀도와 50슬롯 처리량</title>',
        '<desc id="desc">두 회차의 총시간으로 계산한 토큰과 정답 처리량, 프롬프트 처리를 시작하기 전후의 평균 대기 시간.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Noto Sans CJK KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif">',
    ]

    def label(x, y, s, n=17, color=ink, bold=False, end=False):
        weight = 700 if bold else 400
        anchor = "end" if end else "start"
        svg.append(
            f'<text x="{x}" y="{y}" font-weight="{weight}" text-anchor="{anchor}" font-size="{n}" fill="{color}">{escape(str(s))}</text>'
        )

    def bar(x, y, w, h, color):
        svg.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>'
        )

    label(34, 43, "GB10 한 대에서 450문항을 얼마나 빨리 처리했나", 26, bold=True)
    label(
        34,
        78,
        "Qwen4-35B-A3B   /   객관식 250 · 수학 200   /   50슬롯   /   정순과 역순 각 한 번",
        17,
        gray,
    )
    label(34, 127, "가중치 배치", 17, gray, True)
    label(202, 127, "초당 생성 토큰", 18, blue, True)
    label(662, 127, "분당 정답", 18, green, True)
    for i, r in enumerate(rows):
        y = 150 + i * 52
        label(34, y + 20, NAMES[r["profile"]], 19, bold=True)
        for x, key, cap, c in (
            (202, "queue_tok_s", 260, blue),
            (662, "queue_correct_min", 180, green),
        ):
            v = r[key]
            ev.check(0 < v <= cap, "Update chart scale")
            bar(x, y, 298, 26, shade)
            bar(x, y, 298 * v / cap, 26, c)
            label(x + 392, y + 21, f"{v:.2f}", 19, c, True, True)
    bar(34, 318, 1022, 1, "#cad9e0")
    label(34, 365, "한 요청의 첫 토큰까지 걸린 평균 시간", 21, bold=True)
    bar(556, 350, 15, 15, "#596f8e")
    label(580, 364, "프롬프트 처리 전", 16, gray)
    bar(768, 350, 15, 15, "#c46724")
    label(792, 364, "처리 시작 후 첫 ID 수신까지", 16, gray)
    for i, r in enumerate(rows):
        y = 392 + i * 47
        label(34, y + 19, NAMES[r["profile"]], 18, bold=True)
        a, b = r["start_mean_ms"] / 1e3, r["start_to_first_mean_ms"] / 1e3
        ev.check(0 < a + b <= 35, "Update delay scale")
        scale = 540 / 35
        bar(202, y, 540, 23, shade)
        bar(202, y, a * scale, 23, "#596f8e")
        bar(202 + a * scale, y, b * scale, 23, "#c46724")
        label(1054, y + 19, f"{a:.2f} + {b:.2f} ≈ {a + b:.2f}초", 18, ink, False, True)
    label(
        34,
        570,
        "대기는 각 과제를 한꺼번에 제출한 시점부터 측정했다. 생성 길이는 가중치마다 다르다.",
        17,
        gray,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    base = ev.OUT.parent
    folder = base / "blend-queue"
    rows, groups = collect(base, folder)
    for name, content in (
        ("service.csv", csv_table(rows)),
        ("delays.csv", csv_table(groups)),
        ("service.svg", chart(rows)),
    ):
        p = folder / name
        if args.write:
            p.write_bytes(content.encode())
        ev.check(p.read_bytes() == content.encode(), f"Changed {name}")
    print("Verified 2,700 arrivals against weighted throughput, median and P95")
