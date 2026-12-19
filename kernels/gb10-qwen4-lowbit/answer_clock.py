"""Compare total time per correct response, including all failed calls."""

from html import escape
from math import ceil

import evidence as ev
import paired
from answer_changes import LABELS

NAMES = {
    "reference": "Transformers 원본",
    "lossless-plus": "KREW 무손실 · MTP 2",
    "rust": "W1A8 초안 검색",
    "expert": "전문가 압축과 저비트 초안",
    "wide": "최대 일곱 후보",
    "head-qkv": "W4 후보와 QKV",
    "gate-kv": "공유 게이트와 희소 KV",
    "attn-proj": "추가 투영과 QKV+Z",
}


def draw(rows):
    table = {}
    for v in rows:
        if v["task"] != "all":
            continue
        name = v["profile"]
        ev.check(
            name not in table
            and name in (LABELS | NAMES)
            and v["questions"] == 450
            and 0 <= v["correct"] <= 450
            and 0 <= v["matching_sequences"] <= 450
            and 0 <= v["wrong_share"] <= 1,
            "Invalid chart row",
        )
        table[name] = v
    categories = [
        ("목표 모델의 BF16 비트 보존", [k for k in NAMES if k in table]),
        ("KREW · 가중치만으로 양자화", [k for k in paired.INTERNAL[2:] if k in table]),
        (
            "다른 구현 · 호출 방식과 가중치가 다름",
            [k for k in paired.PEERS if k in table],
        ),
    ]
    ev.check(
        {k for _, group in categories for k in group} == table.keys()
        and "reference" in table,
        "Missing timing path",
    )
    axis = max(1, ceil(max(x["seconds_per_correct"] or 0 for x in table.values())))
    ink, note, good, wrong = "#102D43", "#486471", "#087464", "#B34A1F"
    h = 214 + len(table) * 42 + sum(36 for _, group in categories if group)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="{h}" viewBox="0 0 1160 {h}" role="img" aria-labelledby="title desc">',
        '<title id="title">450개 요청에서 정답 한 개를 얻는 데 걸린 시간</title>',
        '<desc id="desc">각 막대는 전체 호출 시간을 정답 수로 나눈 값이다. 정답과 오답을 만드는 데 쓴 시간을 색으로 나눈다. 짧을수록 시간이 적게 든다.</desc>',
        '<g font-family="DejaVu Sans, Noto Sans CJK KR, Apple SD Gothic Neo, sans-serif">',
    ]

    def rect(x, y, w, height, fill):
        svg.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{height:g}" fill="{fill}"/>'
        )

    def text(x, y, s, color=ink, size=17, anchor="start", bold=False):
        label = escape(str(s))
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{label}</text>'
        )

    rect(0, 0, 1160, h, "#FCFEFF")
    rect(0, 0, 8, h, good)
    text(34, 44, "오답까지 포함해 정답 한 개를 얻는 데 든 시간", size=28, bold=True)
    text(
        34,
        80,
        "GB10 한 대  ·  한국어 객관식 250개와 수학 100문제의 한글·영문 쌍",
        note,
        18,
    )
    for x, label, color in [
        (785, "정답 생성 시간", good),
        (965, "오답 생성 시간", wrong),
    ]:
        rect(x, 65, 16, 16, color)
        text(x + 25, 80, label, color)
    text(34, 123, "실행 경로", bold=True)
    for x, label in [
        (305, "원본 ID 일치"),
        (436, "정답 수"),
        (755, "정답당 초  ·  짧을수록 빠름"),
        (1075, "오답 시간 비중"),
    ]:
        text(x, 123, label, anchor="middle", bold=True)
    y = 139
    for section, group in categories:
        if not group:
            continue
        rect(24, y, 1114, 36, "#E7EFF4")
        text(34, y + 24, section, note, 16, bold=True)
        for x, lab in [(500, "0"), (695, f"{axis / 2:g}"), (890, f"{axis}초")]:
            text(x, y + 24, lab, note, 15, "middle")
        y += 36
        for i, key in enumerate(group):
            v = table[key]
            if i % 2:
                rect(24, y, 1114, 42, "#F3F7FA")
            for x in (500, 695, 890):
                rect(x, y, 1, 42, "#C0D2DC")
            text(34, y + 27, NAMES.get(key, LABELS.get(key)), size=16)
            text(305, y + 27, v["matching_sequences"], anchor="middle")
            text(436, y + 27, v["correct"], anchor="middle", bold=True)
            seconds = v["seconds_per_correct"]
            if seconds is not None:
                scale = 390 * seconds / axis
                split = scale * (1 - v["wrong_share"])
                rect(500, y + 13, split, 16, good)
                rect(500 + split, y + 13, scale - split, 16, wrong)
            value = f"{seconds:.3f}" if seconds is not None else "—"
            text(970, y + 27, value, anchor="end", bold=True)
            text(1075, y + 27, f"{100 * v['wrong_share']:.1f}%", note, anchor="middle")
            y += 42
    text(
        34,
        y + 29,
        "모든 경로에 같은 입력 ID를 넣었다. 첫 토큰과 오답 시간을 포함하며, 생성한 토큰 수는 경로마다 다를 수 있다.",
        note,
        16,
    )
    text(
        34,
        y + 55,
        "원본 ID 일치는 생성한 토큰열 전체가 같은 요청 수다. 로짓 비트와 언어별 점수는 별도의 검사로 확인한다.",
        note,
        16,
    )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"
