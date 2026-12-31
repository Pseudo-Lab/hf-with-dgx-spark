"""Compare shared prefill latency and end-to-end FIFO throughput on GB10."""

import argparse
import csv
import io
from html import escape
from pathlib import Path
from statistics import median

import evidence as ev
import packed_queue_check as check

KEYS = ("ring-mid", "microscale")
NAMES = ("W3", "P4", "무손실")
INK, FAINT, PALE = "#112d40", "#4f687c", "#dae5eb"
GRAY, BLUE, GREEN, PLUM = "#728699", "#1767ad", "#007463", "#785189"


def collect(root):
    packed = ev.read(root / "summary.json")
    ref = ev.read(root.parent / "drain" / "summary.json")
    passes = [packed[k]["runs"] for k in KEYS]
    passes.append(ref["summary"]["B"]["all"]["passes"])
    rows = []
    for name, runs in zip(NAMES, passes, strict=True):
        ev.check(len(runs) == 2, "Need forward and reverse order")
        for order, row in zip(("original", "reversed"), runs, strict=True):
            ev.check(row["requests"] == 450, "Wrong row count")
            rows.append(
                dict(
                    profile=name,
                    order=order,
                    **{
                        key: row[key]
                        for key in (
                            "requests",
                            "correct",
                            "tokens",
                            "steps",
                            "useful",
                            "positions",
                            "wall_seconds",
                            "wall_tok_s",
                            "first_ms_p50",
                            "first_ms_p95",
                            "last_ms_p50",
                            "last_ms_p95",
                        )
                    },
                    correct_per_minute=row["correct"] * 60 / row["wall_seconds"],
                )
            )
    latency = []
    for name, key in zip(NAMES[:2], KEYS, strict=True):
        waves = ev.read(root / (key + ".json"))["waves"]
        for order, wave in zip(("original", "reversed"), waves, strict=True):
            for i, run in enumerate(wave["runs"]):
                latency.append(
                    {
                        "profile": name,
                        "order": order,
                        "run": i + 1,
                        "width": run["width"],
                        "seconds": run["ns"] / 1e9,
                    }
                )
    return latency, rows


def csv_table(rows):
    buf = io.StringIO()
    out = csv.DictWriter(buf, rows[0], lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return buf.getvalue()


def chart(latency, rows):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1090 622" width="1090" height="622" role="img" aria-labelledby="title desc">',
        '<title id="title">GB10에서 여러 요청을 함께 처리한 Qwen 4</title>',
        '<desc id="desc">위쪽은 48개 요청 모두 첫 토큰을 받기까지 걸린 시간이다. 아래쪽은 450개 응답을 마칠 때까지의 토큰 처리량과 분당 정답 수다.</desc>',
        '<rect width="1090" height="622" rx="14" fill="#f6f9fb"/>',
        '<g font-family="Noto Sans CJK KR, Noto Sans KR, sans-serif">',
    ]

    def label(x, y, s, n=16, *, heavy=False, end=False, ink=INK):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{n}" font-weight="{700 if heavy else 400}" text-anchor="{"end" if end else "start"}" fill="{ink}">{escape(s)}</text>'
        )

    def bar(x, y, w, h, c):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="3" fill="{c}"/>'
        )

    label(30, 44, "48개 요청 모두 첫 토큰을 내기까지", 25, heavy=True)
    label(
        1058,
        43,
        "4회 중앙값과 회차별 관측값  ·  짧을수록 빠름",
        16,
        ink=FAINT,
        end=True,
    )
    top = max(r["seconds"] for r in latency)
    for i, (name, color) in enumerate(zip(NAMES[:2], (BLUE, GREEN), strict=True)):
        y = 80 + i * 88
        label(32, y + 34, name, 23, heavy=True, ink=color)
        med = []
        for j, (n, tag, tint) in enumerate(
            ((1, "한 요청씩", GRAY), (8, "최대 8개", color))
        ):
            times = [
                r["seconds"]
                for r in latency
                if r["profile"] == name and r["width"] == n
            ]
            ev.check(len(times) == 4, "Missing wave")
            val = median(times)
            med.append(val)
            cy = y + j * 34
            label(106, cy + 17, tag, 16, ink=FAINT)
            bar(209, cy, 568 * val / top, 22, tint)
            for k, seconds in enumerate(times):
                parts.append(
                    f'<circle cx="{209 + 568 * seconds / top:.2f}" cy="{cy + 5 + k * 4}" r="3" fill="#fff" stroke="{INK}" stroke-width="0.9"/>'
                )
            label(880, cy + 18, f"{val:.3f}초", 17, heavy=True, end=True)
        label(
            1058,
            y + 34,
            f"{(med[1] / med[0] - 1) * 100:+.1f}%",
            22,
            heavy=True,
            end=True,
            ink=color,
        )
    bar(30, 246, 1028, 2, PALE)
    label(30, 294, "450문항을 모두 마칠 때까지", 25, heavy=True)
    label(
        1058,
        293,
        "50슬롯  ·  첫 토큰 포함  ·  두 순서 합산  ·  클수록 빠름",
        16,
        ink=FAINT,
        end=True,
    )
    data = []
    for name in NAMES:
        subset = [r for r in rows if r["profile"] == name]
        total = sum(r["wall_seconds"] for r in subset)
        data.append(
            (
                sum(r["tokens"] for r in subset) / total,
                60 * sum(r["correct"] for r in subset) / total,
            )
        )
    for j, (x, tag) in enumerate(((151, "생성 토큰/초"), (633, "정답/분"))):
        label(x, 345, tag, 18, heavy=True)
        high = max(p[j] for p in data)
        for i, (name, color) in enumerate(zip(NAMES, (BLUE, GREEN, PLUM), strict=True)):
            y = 366 + i * 50
            if j == 0:
                label(32, y + 21, name, 21, heavy=True, ink=color)
            val = data[i][j]
            bar(x, y, 310 * val / high, 26, color)
            label(x + 412, y + 21, f"{val:.2f}", 18, heavy=True, end=True)
    bar(30, 517, 1028, 2, PALE)
    label(
        31,
        557,
        "각 형식의 단일 요청과 응답을 대조했다. W3와 P4는 BF16과 다른 답을 낼 수 있다.",
        17,
        ink=FAINT,
    )
    label(
        31,
        588,
        "무손실은 앞서 측정한 별도 실행이다. 가중치와 출력층 경로가 달라 양자화만의 효과로 해석할 수 없다.",
        16,
        ink=FAINT,
    )
    return "\n".join(parts + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=check.OUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    latency, rows = collect(a.root)
    for name, body in (
        ("prefill.csv", csv_table(latency)),
        ("queue.csv", csv_table(rows)),
        ("service.svg", chart(latency, rows)),
    ):
        path = a.root / name
        if a.write:
            path.write_bytes(body.encode())
        ev.check(path.read_bytes() == body.encode(), f"Changed {name}")
    print("Verified prefill and FIFO CSVs and figure")
