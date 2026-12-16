"""Show paired throughput effects without mixing together different runs."""

import csv
import io
from html import escape
from math import ceil, floor

import evidence as ev

# Each row is one prespecified contrast within its own experiment.
SELECTED = (
    ("search", "AB", "초안 검색", "W2 → CUDA Rust W1A8"),
    ("experts", "AC", "전문가와 초안", "지수 압축과 MTP W8·W4"),
    ("wide", "AB", "MTP 정책", "최대 5개 → 7개와 중단 기준"),
    ("head-qkv", "AC", "출력층과 QKV", "W4 색인과 무손실 QKV 저장"),
    ("gate-kv", "DC", "공유 투영", "게이트·라우터와 희소 어텐션"),
    ("attn-proj", "BC", "어텐션 투영", "QKV와 Z 결합 및 80개 투영"),
)


def records(effects, studies):
    rows = {
        (r["control"], r["variant"]): r
        for r in csv.DictReader(io.StringIO(effects))
        if r["metric"] == "decode"
    }
    for study, pair, label, change in SELECTED:
        if study not in studies:
            continue
        key = (study + "/" + pair[0], study + "/" + pair[1])
        ev.check(key in rows, "Missing primary contrast")
        entry = rows[key]
        values = [
            (float(entry[k]) - 1) * 100
            for k in ("variant_over_control", "omit_one_min", "omit_one_max")
        ]
        yield key, label, change, values, entry["faster_prompts"]


def render(results, effects, studies):
    data = list(records(effects, studies))
    bounds = [q for _, _, _, values, _ in data for q in values]
    low = min(0, floor(min(bounds) - 0.025))
    high = max(1, ceil(max(bounds) + 0.025))
    step = max(1, ceil((high - low) / 5))
    high = low + step * ceil((high - low) / step)
    width, height = 1120, 238 + 86 * len(data)
    ink, note, fast, slow = "#102d43", "#4a6478", "#006657", "#9a421e"
    text_color = "#234864"
    nodes = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen 4의 생성 결과를 유지한 네트워크 전체의 속도 변화</title>',
        '<desc id="desc">각 행은 별도 실험에서 조건을 번갈아 실행한 결과다. 중심점은 전체 디코딩 속도 변화이고 굵은 선은 한 문항씩 제외한 변화 범위다. 표의 단위는 토큰/초와 퍼센트다.</desc>',
        '<g font-family="DejaVu Sans, Noto Sans CJK KR, Apple SD Gothic Neo, sans-serif">',
    ]

    def rect(x, y, w, h, fill):
        nodes.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')

    def label(x, y, text, *, size=18, color=ink, bold=False, align="start"):
        nodes.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{align}">{escape(str(text))}</text>'
        )

    def at(value):
        return round(560 + 318 * (value - low) / (high - low), 2)

    rect(0, 0, width, height, "#fcfeff")
    rect(0, 0, 9, height, fast)
    label(
        35, 44, "GB10 한 대에서 Qwen 4의 디코딩이 얼마나 빨라졌나", size=28, bold=True
    )
    label(
        35,
        79,
        "배치 1   ·   같은 12문항에 태그 2개   ·   512토큰   ·   첫 토큰 이후   ·   생성 ID 일치",
        color=note,
    )
    rect(24, 100, width - 44, 51, "#e8eff5")
    label(36, 132, "한 실험에서 바꾼 조건", color=text_color, bold=True)
    label(446, 132, "속도 전 → 후", color=text_color, bold=True, align="middle")
    label(985, 132, "변화", color=text_color, bold=True, align="end")
    label(1086, 132, "우세 문항", color=text_color, bold=True, align="end")
    for i in range(len(data)):
        if i % 2:
            rect(24, 151 + 86 * i, width - 44, 86, "#f3f7fa")
    for tick in range(low, high + 1, step):
        xx = at(tick)
        label(
            xx,
            132,
            ("+" if tick > 0 else "") + str(tick) + "%",
            color=note,
            align="middle",
            size=16,
        )
        rect(xx, 151, 1, 86 * len(data), "#d1e0e8" if tick else "#8ea3b0")
    for i, (key, title, change, (main, a, b), wins) in enumerate(data):
        y = 194 + i * 86
        color = fast if main >= 0 else slow
        left, right = (results[k]["decode"] for k in key)
        label(36, y - 6, title, size=21, bold=True)
        label(36, y + 22, change, size=17, color=note)
        label(446, y + 6, f"{left:.2f} → {right:.2f}", align="middle")
        rect(min(at(main), at(0)), y - 1, round(abs(at(main) - at(0)), 2), 2, "#abc4cb")
        rect(at(a), y - 4, max(1, round(at(b) - at(a), 2)), 8, color)
        for endpoint in (a, b):
            rect(at(endpoint), y - 8, 1.5, 16, color)
        nodes.append(f'<circle cx="{at(main)}" cy="{y}" r="6" fill="{color}"/>')
        label(985, y + 6, f"{main:+.2f}%", align="end", size=19, bold=True, color=color)
        label(1086, y + 6, wins + "/12", align="end", size=18)
    label(
        35,
        height - 49,
        "점은 전체 속도 변화, 굵은 선은 질문을 하나씩 뺐을 때의 범위다. 속도의 단위는 토큰/초다.",
        size=16,
        color=note,
    )
    label(
        35,
        height - 20,
        "각 행은 같은 실험 안에서 짝지은 결과다. 실행 조건이 달라 행 사이의 개선율은 더할 수 없다.",
        size=16,
        color=note,
    )
    return "\n".join([*nodes, "</g></svg>", ""])
