"""Render local and published token losses without pooling model or server paths."""

import argparse
import json
import math
from html import escape

import spark_fidelity_check as c
import spark_panel as p
import spark_receipts as s

LOCAL = {
    "lossless-plus": "BF16 원본 · 무손실 Rust",
    "channel4": "Channel4",
    "ring-mid": "순환형 W3",
    "microscale": "P4",
}


def series(q, d):
    ref = q[c.REF]
    keys = ("short", "long_code")
    base = tuple(ref[k]["mean_nll"] for k in keys)
    rows = []
    for tag, label in LOCAL.items():
        a, b = (q[tag][k] for k in keys)
        s.check(
            (a["count"], b["count"]) == (s.SHORT, s.LONG), "Incomplete local evaluation"
        )
        pair = tuple(v["mean_nll"] for v in (a, b))
        s.check((pair == base) == (tag == c.EXACT), "Different reference")
        for v, x, y in zip((a, b), pair, base, strict=True):
            s.check(v["shift"] == x - y and v["mean_kl"] >= 0, "Changed local shift")
        rows.append((label, *pair, a["ci"]))
    remote = [
        (p.label(x), x["nll"]["short"], x["nll"]["long_32k"], None)
        for x in p.main_rows(d)
        if all(x["nll"][k] is not None for k in ("short", "long_32k"))
    ]
    s.check(len(remote) == 15, "Changed comparison set")
    return rows + sorted(remote, key=lambda x: x[1:3])


def svg(rows):
    b1, b2 = rows[0][1:3]
    check = s.check
    check(len(rows) == 19, "Wrong comparison size")
    ink, muted, teal, blue, grid = "#142d43", "#455f72", "#016e60", "#315d99", "#d5e1eb"
    buf = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1170" height="975" viewBox="0 0 1170 975" role="img" aria-labelledby="t d">',
        '<title id="t">같은 공개 문서에서 BF16 원본 대비 토큰 예측의 차이</title>',
        '<desc id="d">왼쪽은 짧은 문서 46개, 오른쪽은 긴 코드 한 개다. 원본과의 NLL 차이가 낮을수록 실제 다음 토큰에 높은 확률을 줬다. 로컬과 공개 서버를 분리했다.</desc>',
        '<rect width="1170" height="975" fill="#fbfcfd"/>',
        '<g font-family="Noto Sans CJK KR, Noto Sans KR, sans-serif">',
    ]

    def text(x, y, msg, size=15, col=ink, weight=400, anchor="start"):
        buf.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{col}" text-anchor="{anchor}">{escape(str(msg))}</text>'
        )

    def line(x1, x2, y1, y2, color=grid, width=1):
        buf.append(
            f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    def mark(x, y, r, color):
        buf.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def at(z, v):
        check(math.isfinite(v) and -3 < v < 28, "Point outside axis")
        return round(z + 9.5 * v, 2)

    text(
        31, 38, "Qwen4-35B-A3B    /    DGX Spark    /    SparkModelBench", 16, teal, 700
    )
    text(31, 83, "다음 토큰을 예측할 때 원본과 얼마나 달라졌나", 31, ink, 700)
    text(
        31,
        118,
        "원본과의 평균 음의 로그 확률 차이 × 1,000    ·    낮을수록 정답에 부여한 확률이 높음    ·    숫자 열은 실제 NLL",
        16,
        muted,
    )
    text(31, 166, "로컬 모델", 16, teal, 700)
    for z, edge, name in (
        (336, 704, "짧은 문서 46개  ·  24,205토큰"),
        (763, 1134, "긴 코드 1개  ·  31,466토큰"),
    ):
        text(z - 15, 155, name, 16, ink, 700)
        text(edge, 185, "NLL", 14, muted, 600, "end")
        for t in (0, 5, 10, 15, 20, 25):
            text(at(z, t), 185, t, 14, muted, 500, "middle")
    buf.append('<rect x="24" y="195" width="1122" height="140" fill="#e5f3f0"/>')
    text(31, 367, "공개 서버 15개", 16, blue, 700)
    text(193, 367, "짧은 문서의 NLL이 낮은 순서", 14, muted)
    for i in range(15):
        if i % 2 == 0:
            buf.append(
                f'<rect x="24" y="{382 + 33 * i}" width="1122" height="33" fill="#edf3f9"/>'
            )
    for z in (336, 763):
        for t in (0, 5, 10, 15, 20, 25):
            col = grid if t else "#788e9f"
            for top, bottom in ((195, 335), (382, 877)):
                line(at(z, t), at(z, t), top, bottom, col)
    for i, (name, a, b, ci) in enumerate(rows):
        local = i < 4
        color = teal if local else blue
        y = 213 + i * 35 if local else 399 + (i - 4) * 33
        text(31, y + 5, name, 14, ink, 600 if local else 500)
        if local:
            lo, hi = ci
            check(lo <= a - b1 <= hi, "Unexpected reference interval")
            line(at(336, 1000 * lo), at(336, 1000 * hi), y, y, color, 2)
            for t in ci:
                z = at(336, 1000 * t)
                line(z, z, y - 5, y + 5, color, 1.7)
        for origin, edge, v, base in ((336, 704, a, b1), (763, 1134, b, b2)):
            mark(at(origin, 1000 * (v - base)), y, 5, color)
            text(edge, y + 5, f"{v:.6f}", 15, color, 700 if local else 500, "end")
    text(
        31,
        916,
        "선은 짧은 문서에서 로컬 모델과 원본의 차이에 대한 95% 문서 재표집 구간이다. 긴 코드와 외부 수치에는 구간을 추정하지 않았다.",
        15,
        muted,
    )
    text(
        31,
        945,
        "외부 서버의 점수는 제출자가 보고한 값이다. 생성과 채점에 다른 가중치를 사용한 경우도 있어 답변 품질 순위로 해석할 수 없다.",
        15,
        muted,
    )
    buf.append("</g></svg>")
    return "\n".join(buf) + "\n"


def diagnostics():
    """Secondary contrasts after the primary comparisons. No external pooling."""
    docs = {
        tag: json.loads((c.OUT / (tag + ".json")).read_text())["rows"]
        for tag in c.PROFILES
    }
    times = {
        tag: {
            "first_ns": r[0]["prefill_ns"],
            "short_ns": sum(x["prefill_ns"] for x in r[:-1]),
            "long_ns": r[-1]["prefill_ns"],
            "all_ns": sum(x["prefill_ns"] for x in r),
        }
        for tag, r in docs.items()
    }
    contrast = {}
    for peer in ("ring-mid", "microscale"):
        d = c.summary(docs["channel4"][:-1], docs[peer][:-1])
        contrast[peer] = {k: d[k] for k in ("count", "shift", "ci", "lower_nll")}
    return {"prefill": times, "short_channel4_minus_peer": contrast}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    q = json.loads((c.OUT / "summary.json").read_text())
    chart = svg(series(q, s.frozen()))
    dest = c.OUT / "nll.svg"
    post = c.OUT / "contrasts.json"
    raw = s.pack(diagnostics())
    if a.write:
        dest.write_text(chart)
        post.write_bytes(raw)
    s.check(post.read_bytes() == raw, "Stale diagnostics")
    s.check(dest.read_text() == chart, "Stale next-token comparison")


if __name__ == "__main__":
    main()
