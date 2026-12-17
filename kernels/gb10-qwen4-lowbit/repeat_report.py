"""Put repeated substitutions next to partial edits and a no-edit request."""

import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

import evidence as ev
import lookup_check as check
import lookup_report as base

LABELS = {
    "ledger": "장부 상태 변경",
    "rename": "자바스크립트 이름 변경",
    "rooms": "한국어 시설 목록",
    "servers": "서버 주소 YAML",
    "passes": "중국어 통행 표",
    "area": "지역명 CSV",
    "archive": "48행 보관 표",
    "partial": "첫 두 행만 변경",
    "digest": "내용 요약",
}
METHODS = ("reference", "answer", "wide", "edit")
EXTRAS = (
    "edited_blocks",
    "improved_blocks",
    "worsened_blocks",
    "extra_accepted",
    "missed_accepts",
)


def group(ref, fast):
    truth = ref["proof"]["reference"]
    ev.check(set(truth) == LABELS.keys(), "Unexpected request panel")
    stats = {
        k: {
            method: check.stats(
                method,
                k,
                ref if method == "reference" else fast,
                truth[k],
                repeats=True,
            )
            for method in METHODS
        }
        for k in LABELS
    }
    for k in LABELS:
        for method in ("wide", "edit"):
            times = [r["samples"][k] for r in fast["runs"] if r["method"] == method]
            stats[k][method]["pooled"] = base.rate(times)
    keys = list(LABELS)
    sets = {
        "earlier": keys[:2],
        "additional": keys[2:7],
        "replace": keys[:7],
        "controls": keys[7:],
        "all": keys,
    }
    sections = {}
    for name, cases in sets.items():
        sections[name] = {
            method: base.totals(
                (ref if method == "reference" else fast)["runs"], stats, cases, method
            )
            for method in METHODS
        }
        candidate = sections[name]["edit"]
        candidate.update(
            {key: sum(stats[k]["edit"][key] for k in cases) for key in EXTRAS}
        )
    return {"tasks": stats, "sections": sections}


def chart(data):
    rows = data["tasks"]
    prior = "#8499aa"
    new = "#007663"
    dark = "#172e42"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 792" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen 4의 반복 편집에서 요청별 처리량과 검증 횟수</title>',
        '<desc id="desc">첫 토큰을 포함한 처리량이다. 두 방법 모두 목표 모델의 확인을 거친다. 검증 블록의 수와 바뀐 제안의 효과도 표시한다.</desc>',
        '<rect width="1160" height="792" fill="#f6f9fb"/>',
        '<g font-family="Noto Sans CJK KR,Malgun Gothic,sans-serif">',
    ]

    def label(x, y, s, size=16, color=dark, bold=False, anchor="start"):
        w = 700 if bold else 400
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{w}" fill="{color}">{escape(str(s))}</text>'
        )

    def box(x, y, w, h, fill):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}" rx="3"/>'
        )

    label(26, 41, "같은 치환을 다시 제안하면 검증 횟수가 줄어들까?", 27, bold=True)
    label(
        26,
        78,
        "Qwen 4 · GB10 한 대 · 첫 토큰 포함 · 네 번의 총 출력 토큰 수 / 총시간",
        17,
    )
    for x, c, s in ((26, prior, "원문 연장"), (192, new, "치환 반영")):
        box(x, 99, 22, 11, c)
        label(x + 31, 111, s, 16, bold=True)
    label(26, 150, "작업", 16, bold=True)
    label(254, 150, "생성 처리량 (토큰/초)", 16, bold=True)
    label(754, 150, "속도 배율", 16, bold=True, anchor="end")
    label(935, 150, "검증 블록 수", 16, bold=True, anchor="end")
    label(1126, 150, "개선 / 손해", 16, bold=True, anchor="end")
    top = (
        math.ceil(
            max(rows[k][m]["pooled"]["wall"] for k in LABELS for m in ("edit", "wide"))
            / 50
        )
        * 50
    )
    for i, (key, title) in enumerate(LABELS.items()):
        y = 164 + i * 58 + (12 if i >= 7 else 0)
        row = rows[key]
        a, b = row["wide"], row["edit"]
        box(
            14,
            y,
            1130,
            56,
            ("#e4f3ee" if i < 7 else "#e8edf2") if i % 2 == 0 else "#ffffff",
        )
        label(26, y + 34, title, 16, bold=True)
        for j, (record, color) in enumerate(((a, prior), (b, new))):
            val = record["pooled"]["wall"]
            w = 337 * val / top
            box(254, y + 10 + j * 22, w, 13, color)
            label(round(263 + w), y + 23 + j * 22, f"{val:.1f}", 15, bold=True)
        ratio = b["pooled"]["wall"] / a["pooled"]["wall"]
        label(
            754,
            y + 35,
            f"{ratio:.2f}×",
            17,
            new if ratio > 1 else "#95400f",
            True,
            "end",
        )
        label(935, y + 35, f"{a['blocks']} → {b['blocks']}", 17, anchor="end")
        label(
            1126,
            y + 35,
            f"{b['improved_blocks']} / {b['worsened_blocks']}",
            17,
            anchor="end",
        )
    label(
        26,
        739,
        "배율과 검증 블록 수는 두 실행을 비교한다. 마지막 열은 치환한 실행의 같은 위치에서 원문을 제안했을 때와 대조한다.",
        15,
    )
    label(
        26,
        766,
        "후보가 연속으로 더 많이 채택된 블록 수를 개선으로, 더 적게 채택된 블록 수를 손해로 센다. 아래 두 행은 대조군이다.",
        15,
    )
    return ("\n".join([*svg, "</g>", "</svg>"]) + "\n").encode()


def report(folder, write):
    result = group(ev.read(folder / "reference.json"), ev.read(folder / "mixer.json"))
    for name, raw in (
        (
            "groups.json",
            (
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode(),
        ),
        ("rates.svg", chart(result)),
    ):
        target = folder / name
        if write:
            target.write_bytes(raw)
        ev.check(target.read_bytes() == raw, "Stale repeat comparison " + name)
    print(
        "Verified repeated edits and controls across", len(result["tasks"]), "requests"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", nargs="?", type=Path, default=check.OUT.with_name("repeat-edits")
    )
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    report(a.folder, a.write)
