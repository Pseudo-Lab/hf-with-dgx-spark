"""Draw one matched 32,257-token Korean table example at three timing boundaries."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
KEY = "32768-table"
INPUT = "aa0ca5c65c651b5ea16e735d239fb4768c32be9390c3f6931abdc55308fc62a3"
POLICIES = ("auto", "values8")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def collect(root):
    def read(name, key):
        return json.loads((root / ("hf-value-" + name) / (key + ".json")).read_text())

    scores = read("answers", "summary")
    stats = read("tiles", "summary")
    check(tuple(scores["order"]) == POLICIES, "Unexpected arms")
    result = []
    outputs = {}
    for model, arm, workers in [("bf16", "staged", (3, 4)), ("w3", "w3", (0, 7))]:
        measured = read("tiles", str(workers[0]) + "-" + arm)
        ckpt = measured["prompt"][KEY]["input"]
        check(ckpt == INPUT and measured["arm"] == arm, "Wrong input IDs")
        proof = stats[arm]["cases"][KEY]
        check(
            measured["verified"] == stats[arm]["verified"]
            and proof["tokens"] == 32257
            and proof["selected"] == "attend_pairs8",
            "Wrong case or dispatch",
        )
        times = []
        layers = measured["samples"][KEY]["layers"]
        check(len(layers) == 10, "Missing QSA layer")
        for name in ("attend_pairs", "attend_pairs8"):
            ms = sum(median(r["ms"][name]) for r in layers)
            check(ms == proof["ms"][name], "Different event times")
            times.append(ms)
        data = [read("answers", f"{i}-{arm}") for i in workers]
        for record in data:
            check(
                record["arm"] == arm
                and record["inputs"][KEY] == ckpt
                and record["source"] == measured["source"]
                and record["revision"] == measured["revision"]
                and record["answer"][KEY]["tokens"] == 512
                and record["answer"] == data[0]["answer"]
                and all(row["eos"] is False for row in record["answer"].values()),
                "Mismatched question, model or response",
            )
        outputs[model] = {k: v["output"] for k, v in data[0]["answer"].items()}
        rows = [times]
        for field in ("first", "total"):
            pair = []
            for policy in POLICIES:
                ns = [
                    item[field + "_ns"]
                    for worker in data
                    for item in worker["complete"]
                    if item["key"] == KEY and item["policy"] == policy
                ]
                check(
                    len(ns) == 4 and all(type(t) is int and t > 0 for t in ns),
                    "Missing times",
                )
                pair.append(sum(ns) / len(ns) / 1e6)
            check(
                pair == scores[model]["answers"][KEY][field]["mean_ms"],
                "Different answer totals",
            )
            rows.append(pair)
        result.append(rows)
    check(
        outputs["bf16"].keys() == outputs["w3"].keys()
        and {k: (v == outputs["w3"][k]) for k, v in outputs["bf16"].items()}
        == {"16384-table": True, "16384-explain": False, KEY: True},
        "Different output agreement across precisions",
    )
    return list(zip(*result, strict=True))


def render(rows):
    changes = [100 * (a / b - 1) for row in rows for a, b in row]
    check(
        len(changes) == 6 and all(math.isfinite(v) for v in changes),
        "Invalid timing pairs",
    )
    lo = 5 * math.floor(min(0, *changes) / 5)
    hi = 5 * math.ceil(max(5, *changes) / 5)

    def x(v):
        return 358 + 288 * (v - lo) / (hi - lo)

    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 538" role="img" aria-labelledby="title desc">',
        '<title id="title">GB10 · Qwen 4에서 같은 한국어 표를 생성하는 시간</title>',
        '<desc id="desc">입력 32,257토큰과 출력 512토큰. 두 위치를 함께 처리하면서 값을 읽는 단위를 32키에서 8키로 줄였다. 각 가중치에서 처리량을 비교한다.</desc>',
        '<rect width="960" height="538" rx="14" fill="#f8faf9"/>',
        '<g font-family="Noto Sans CJK KR,Malgun Gothic,Apple SD Gothic Neo,sans-serif" fill="#14353c">',
    ]

    def text(px, y, content, size=17, *, weight=500, shade="#14353c", end=False):
        align = "end" if end else "start"
        out.append(
            f'<text x="{px:.1f}" y="{y}" font-size="{size}" fill="{shade}" font-weight="{weight}" text-anchor="{align}">{escape(content)}</text>'
        )

    text(
        30,
        37,
        "KREW   /   NVIDIA GB10    ·    Qwen4-35B-A3B",
        16,
        weight=700,
        shade="#006958",
    )
    text(30, 79, "같은 한국어 표를 만들 때 어디서 얼마나 빨라졌나", 29, weight=700)
    text(
        30,
        110,
        "입력 32,257토큰   ·   출력 512토큰   ·   32키 단위 읽기에서 8키 단위 읽기로",
        17,
        shade="#425d68",
    )
    out.append('<rect x="24" y="132" width="912" height="38" rx="5" fill="#e5edee"/>')
    for p, t in (
        (37, "측정 구간"),
        (229, "가중치"),
        (357, "처리량 변화"),
        (730, "변화율"),
        (917, "기존 → 새 시간 (초)"),
    ):
        text(p, 158, t, 16, weight=700, end=p >= 730)
    labels = [
        ("희소 어텐션", "10개 층 합계"),
        ("첫 토큰까지", "모델 전체"),
        ("답변 완료까지", "모델 전체"),
    ]
    for i, ((title, scope), row) in enumerate(zip(labels, rows, strict=True)):
        base = 178 + i * 92
        if i:
            out.append(f'<path d="M30 {base}H930" stroke="#d2dddf"/>')
        text(37, base + 38, title, 19, weight=700)
        text(37, base + 63, scope, 15, shade="#536d73")
        for j, (name, (a, b)) in enumerate(zip(("BF16", "W3"), row, strict=True)):
            color = ("#007264", "#3459a1")[j]
            y = base + 19 + 35 * j
            rate = 100 * (a / b - 1)
            text(229, y + 18, name, 17, weight=700, shade=color)
            out.append(
                f'<rect x="{x(lo):.2f}" y="{y + 2}" width="{x(hi) - x(lo):.2f}" height="17" rx="2" fill="#e5ecee"/>'
            )
            out.append(
                f'<rect x="{min(x(0), x(rate)):.2f}" y="{y + 2}" width="{abs(x(rate) - x(0)):.2f}" height="17" rx="2" fill="{color}"/>'
            )
            text(730, y + 18, f"{rate:+.2f}%", 17, weight=700, shade=color, end=True)
            text(917, y + 18, f"{a / 1000:.3f} → {b / 1000:.3f}", 17, end=True)
    out.append('<path d="M30 457H930" stroke="#b8ccce"/>')
    text(
        36,
        485,
        "어텐션은 입력 재배치를 포함한 층별 중앙값의 합이다. 전체 모델은 두 프로세스에서 총 네 번 측정한 평균이다.",
        15,
        shade="#415e66",
    )
    text(
        36,
        513,
        "각 가중치에서 생성 ID, 전 어휘 로짓과 최종 캐시가 기존 실행과 일치했다. 이 표에서는 두 모델의 ID도 같다.",
        15,
        shade="#415e66",
    )
    return "\n".join(out + ["</g>", "</svg>", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=HERE / "gb10-01")
    p.add_argument("--output", type=Path, default=HERE / "value-panels.svg")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = render(collect(a.inputs)).encode()
    if a.write:
        a.output.write_bytes(data)
    check(a.output.read_bytes() == data, "Changed V8 plot")
    print("Matched 32,257-token attention, first token and 512-token response times")


if __name__ == "__main__":
    main()
