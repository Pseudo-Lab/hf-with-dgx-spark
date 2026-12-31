"""Pair 128-request measurements by the exact prompt order and reference traces."""

import argparse
import csv
import io
import math
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

import batch128_check as wide
import batch_check as batch
import evidence as ev

# source, independent setting, both arms and the label printed on each row
CASES = (
    ("fixed", "width", 64, 128, "동시 요청 수", "64개씩 두 번 → 128개 한 번"),
    ("tiles128", "tile", 8, 32, "전문가 가중치 공유", "최대 8개 → 최대 32개"),
    (
        "chains",
        "setup",
        "separate",
        "chains",
        "그래프 준비 검사",
        "슬롯별 실행 → 상태 재사용",
    ),
    ("screen", "panel", 8, 32, "출력 후보 선별", "8개 → 최대 32개"),
    ("attention", "attn_tile", 16, 32, "어텐션 입력", "16개 → 최대 32개"),
    ("mixer", "rust_mixer", False, True, "잔차 혼합", "16개 → 최대 128개"),
)
METRICS = (
    ("decode_tok_s", "합산 디코딩", "토큰/초", 1),
    ("slot_tok_s", "슬롯당 디코딩", "토큰/초", 1),
    ("wall_tok_s", "첫 토큰 포함", "토큰/초", 1),
    ("setup_s", "그래프 준비", "초", -1),
    ("initial_s", "준비와 첫 128건", "초", -1),
)


def valid(path):
    data = ev.read(path)
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Changed source " + path.name,
    )
    return data


def paired(data, field, first, second, refs):
    ev.check(
        data["profile"] == "lossless-plus"
        and data["references"] == [r["verified"] for r in refs],
        "Different weights or references",
    )
    fixed = refs[0]["fixed"] + refs[1]["fixed"]
    ev.check(
        len(fixed) == 128 and len({row["ids_sha256"] for row in fixed}) == 128,
        "Expected 128 distinct requests",
    )
    groups = data["runs"]
    order = (first, second, second, first)
    pair = []
    for j, (row, arm) in enumerate(zip(groups, order, strict=True)):
        width = arm if field == "width" else 128
        schedule = wide.groups(j, tiles=width)
        ev.check(
            type(row[field]) is type(arm)
            and row[field] == arm
            and row["width"] == width
            and row["step"] == j
            and ev.finite(row["setup_s"])
            and row["setup_s"] > 0,
            "Changed arm, width or setup time",
        )
        ev.check(
            row["full"]
            == ev.fingerprint([fixed[k] for part in schedule for k in part]),
            "Wrong output, cache or logits",
        )
        batch.validate_groups(row["timed"], fixed, schedule)
    for arm in (first, second):
        samples = [row for row in groups if row[field] == arm]
        width = arm if field == "width" else 128
        rates = wide.rates(samples, width)
        rates["setup_s"] = mean(row["setup_s"] for row in samples)
        rates["initial_s"] = rates["setup_s"] + rates["wall_seconds"] / 2
        pair.append(rates)
    return pair


def read(root):
    refs = [
        valid(root.parent / name / "reference.json") for name in ("many", "batch128")
    ]
    ev.check(root.name == "batch128", "Use the batch128 result directory")
    lines = []
    for name, field, a, b, label, note in CASES:
        before, after = paired(valid(root / (name + ".json")), field, a, b, refs)
        for key, _, _, direction in METRICS:
            x, y = before[key], after[key]
            ev.check(all(ev.finite(z) and z > 0 for z in (x, y)), "Impossible rate")
            lines.append(
                {
                    "trial": name,
                    "arm": field,
                    "before": a,
                    "after": b,
                    "metric": key,
                    "a": x,
                    "b": y,
                    "change_pct": 100 * (y / x - 1),
                    "benefit_pct": direction * 100 * (y / x - 1),
                }
            )
    return lines


def render(rows):
    ink, muted, green, red = "#112e44", "#435e74", "#00675c", "#a93716"
    bounds = [
        max(
            5,
            5
            * math.ceil(
                max(abs(row["benefit_pct"]) for row in rows if row["metric"] == key) / 5
            ),
        )
        for key, *_ in METRICS
    ]
    end = 166 + 92 * len(CASES)
    h = end + 89
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="{h}" viewBox="0 0 1260 {h}" role="img" aria-labelledby="title desc">',
        '<title id="title">128개 요청을 동시에 제출한 GB10에서 처리량과 대기 시간의 변화</title>',
        '<desc id="desc">각 행은 독립된 비교다. 토큰 처리량이 늘거나 시간이 줄면 이득을 오른쪽에 표시한다. 열마다 막대의 범위가 다르다.</desc>',
        f'<rect width="1260" height="{h}" fill="white"/>',
        '<g font-family="Noto Sans CJK KR,Apple SD Gothic Neo,Malgun Gothic,sans-serif">',
    ]

    def text(x, y, t, size=15, color=ink, w=400, anchor="middle"):
        s.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{w}">{escape(t)}</text>'
        )

    def rule(y):
        s.append(f'<path d="M26 {y}H1234" stroke="#b9cbd6" />')

    text(32, 44, "한 번에 들어온 요청 128개를 처리하는 비용", 28, ink, 700, "start")
    text(1225, 43, "GB10   /   Qwen4-35B-A3B", 17, muted, 700, "end")
    text(
        33,
        76,
        "같은 128개 질문에 64토큰씩 생성했습니다. 각 행은 한 조건만 바꿔 같은 프로세스에서 비교한 결과입니다.",
        17,
        muted,
        400,
        "start",
    )
    rule(95)
    text(41, 127, "바꾼 조건", 18, ink, 700, "start")
    text(41, 151, "기존 → 변경", 15, muted, 400, "start")
    for j, ((_, label, unit, sign), limit) in enumerate(
        zip(METRICS, bounds, strict=True)
    ):
        x = 365 + 192 * j
        text(x, 126, label, 17, ink, 700)
        text(
            x,
            151,
            f"{unit} · {'증가율' if sign == 1 else '단축률'} ±{limit}%",
            14,
            muted,
        )
    for i, spec in enumerate(CASES):
        y = 166 + 92 * i
        if i % 2 == 0:
            s.append(
                f'<rect x="26" y="{y}" width="1208" height="92" fill="#f0f5f9" rx="5"/>'
            )
        text(41, y + 38, spec[-2], 18, ink, 700, "start")
        text(41, y + 64, spec[-1], 15, muted, 400, "start")
        for j, lim in enumerate(bounds):
            x = 365 + 192 * j
            row = rows[i * len(METRICS) + j]
            change = row["benefit_pct"]
            c = green if change >= 0 else red
            text(
                x,
                y + 28,
                f"{change:+.2f}%" if abs(change) >= 0.005 else "0.00%",
                19,
                c,
                700,
            )
            text(x, y + 54, f"{row['a']:.2f} → {row['b']:.2f}", 16)
            s.append(
                f'<path d="M{x - 77} {y + 70}h154" stroke="#c4d3df" stroke-width="2"/>'
            )
            s.append(
                f'<path d="M{x} {y + 70}h{77 * change / lim:.3f}" stroke="{c}" stroke-width="7"/>'
            )
            s.append(
                f'<path d="M{x} {y + 63}v14" stroke="#536e82" stroke-width="1.5"/>'
            )
    rule(end)
    text(
        33,
        end + 31,
        "오른쪽은 처리량 증가 또는 시간 단축입니다. 왼쪽은 처리량 감소 또는 시간 증가입니다. 열마다 막대의 범위가 다릅니다.",
        15,
        muted,
        400,
        "start",
    )
    text(
        33,
        end + 60,
        "마지막 열은 그래프 준비 한 번과 첫 128건의 생성 시간을 더했습니다. 모델을 읽는 시간은 제외했습니다. 행별 개선율은 더하지 않습니다.",
        15,
        muted,
        400,
        "start",
    )
    return "\n".join([*s, "</g>", "</svg>", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=wide.OUT)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    rows = read(args.root)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for suffix, value in (("csv", output.getvalue()), ("svg", render(rows))):
        path = args.root / ("comparison." + suffix)
        if args.write:
            path.write_text(value, encoding="utf-8")
        ev.check(path.read_text(encoding="utf-8") == value, "Stale batch comparison")
    print(f"Verified {len(CASES)} separate paired trials on the same 128 prompts")


if __name__ == "__main__":
    main()
