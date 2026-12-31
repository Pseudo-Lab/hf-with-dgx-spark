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
EXCEPTIONS = {
    "partial": "앞 2행 · 기존",
    "stock": "앞 4행 · 장부",
    "window": "중간 4행 · 한국어",
    "route": "앞 2행 · 중국어",
    "odd": "홀수 항목 · YAML",
    "ends": "앞뒤 3개씩 · YAML",
    "stock_all": "전체 · 장부",
    "area": "전체 · 지역명",
}
GUARDED = ("reference", "wide", "edit", "guard")
METHODS = ("reference", "answer", "wide", "edit")
EXTRAS = (
    "edited_blocks",
    "improved_blocks",
    "worsened_blocks",
    "extra_accepted",
    "missed_accepts",
)


def withheld(row, prompt, ids, limit):
    """Replay the unguarded proposal only at actual guard boundaries."""
    saved = neutral = lost = 0
    spans = dict(row["spans"])
    prefix = 1
    for i, (_, width, used, _) in enumerate(row["events"]):
        if i in spans:
            start = spans[i]
            offer = check.span_check(
                prompt,
                ids[:prefix],
                width,
                start,
                limit - prefix - 1,
                wide=True,
                raw=True,
            )
            edit = check.substituted(offer, prompt, start, ids[:prefix])
            guard = check.substituted(offer, prompt, start, ids[:prefix], guard=True)
            if guard != edit:
                ev.check(guard == offer, "Guard must restore the original proposal")
                n = 0
                for a, b in zip(edit, ids[prefix:]):
                    if a != b:
                        break
                    n += 1
                saved += int(n < used)
                lost += int(n > used)
                neutral += int(n == used)
        prefix += used + 1
    return {"better": saved, "worse": lost, "tied": neutral}


def group(ref, fast, guards=False):
    labels, methods = (EXCEPTIONS, GUARDED) if guards else (LABELS, METHODS)
    truth = ref["proof"]["reference"]
    ev.check(set(truth) == labels.keys(), "Unexpected request panel")
    stats = {
        k: {
            method: check.stats(
                method,
                k,
                ref if method == "reference" else fast,
                truth[k],
                repeats=not guards,
                guards=guards,
            )
            for method in methods
        }
        for k in labels
    }
    for k in labels:
        for method in ("wide", "edit", "guard") if guards else ("wide", "edit"):
            times = [r["samples"][k] for r in fast["runs"] if r["method"] == method]
            stats[k][method]["pooled"] = base.rate(times)
            if method == "guard":
                stats[k][method]["withheld"] = withheld(
                    times[0],
                    fast["inputs"][k],
                    truth[k]["ids"],
                    check.workload(guards=True)[k].limit,
                )
    keys = list(labels)
    sets = (
        {
            "known": keys[:1],
            "additional": keys[1:6],
            "partial": keys[:6],
            "controls": keys[6:],
            "all": keys,
        }
        if guards
        else {
            "earlier": keys[:2],
            "additional": keys[2:7],
            "replace": keys[:7],
            "controls": keys[7:],
            "all": keys,
        }
    )
    sections = {}
    for name, cases in sets.items():
        sections[name] = {
            method: base.totals(
                (ref if method == "reference" else fast)["runs"], stats, cases, method
            )
            for method in methods
        }
        for mode in ("edit", "guard") if guards else ("edit",):
            sections[name][mode].update(
                {key: sum(stats[k][mode][key] for k in cases) for key in EXTRAS}
            )
    return {"tasks": stats, "sections": sections}


def chart(data, guards=False):
    labels, methods, split = (
        (EXCEPTIONS, ("edit", "guard"), 6) if guards else (LABELS, ("wide", "edit"), 7)
    )
    top_line = (
        "예외를 확인하면 같은 치환을 멈추는 편이 빠를까?"
        if guards
        else "같은 치환을 다시 제안하면 검증 횟수가 줄어들까?"
    )
    legend = ("계속 치환", "예외 반영") if guards else ("원문 연장", "치환 반영")
    title = "부분 편집" if guards else "반복 편집"
    bottom = 681 if guards else 739
    height = bottom + 53
    rows = data["tasks"]
    prior = "#8499aa"
    new = "#007663"
    dark = "#172e42"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">Qwen 4의 {title}에서 요청별 처리량과 검증 횟수</title>',
        '<desc id="desc">첫 토큰을 포함한 처리량이다. 두 방법 모두 목표 모델의 확인을 거친다. 검증 블록의 수와 바뀐 제안의 효과도 표시한다.</desc>',
        f'<rect width="1160" height="{height}" fill="#f6f9fb"/>',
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

    label(26, 41, top_line, 27, bold=True)
    label(
        26,
        78,
        "Qwen 4 · GB10 한 대 · 첫 토큰 포함 · 네 번의 총 출력 토큰 수 / 총시간",
        17,
    )
    for x, c, s in ((26, prior, legend[0]), (192, new, legend[1])):
        box(x, 99, 22, 11, c)
        label(x + 31, 111, s, 16, bold=True)
    label(26, 150, "작업", 16, bold=True)
    label(254, 150, "생성 처리량 (토큰/초)", 16, bold=True)
    label(754, 150, "속도 배율", 16, bold=True, anchor="end")
    label(935, 150, "검증 블록 수", 16, bold=True, anchor="end")
    label(1126, 150, "개선 / 손해", 16, bold=True, anchor="end")
    top = (
        math.ceil(
            max(rows[k][m]["pooled"]["wall"] for k in labels for m in methods) / 50
        )
        * 50
    )
    for i, (key, title) in enumerate(labels.items()):
        y = 164 + i * 58 + (12 if i >= split else 0)
        row = rows[key]
        a, b = (row[m] for m in methods)
        box(
            14,
            y,
            1130,
            56,
            ("#e4f3ee" if i < split else "#e8edf2") if i % 2 == 0 else "#ffffff",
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
            f"{b['withheld']['better']} / {b['withheld']['worse']}"
            if guards
            else f"{b['improved_blocks']} / {b['worsened_blocks']}",
            17,
            anchor="end",
        )
    label(
        26,
        bottom,
        "마지막 열은 예외를 반영해 치환을 멈춘 블록만 골라 같은 위치에서 계속 치환했을 때와 비교한다."
        if guards
        else "배율과 검증 블록 수는 두 실행을 비교한다. 마지막 열은 치환한 실행의 같은 위치에서 원문을 제안했을 때와 대조한다.",
        15,
    )
    label(
        26,
        bottom + 27,
        "후보가 연속으로 더 많이 채택된 블록 수를 개선으로, 더 적게 채택된 블록 수를 손해로 센다. 아래 두 행은 대조군이다.",
        15,
    )
    return ("\n".join([*svg, "</g>", "</svg>"]) + "\n").encode()


def report(folder, write, guards=False):
    result = group(
        ev.read(folder / "reference.json"),
        ev.read(folder / "mixer.json"),
        guards=guards,
    )
    for name, raw in (
        (
            "groups.json",
            (
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode(),
        ),
        ("rates.svg", chart(result, guards=guards)),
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
    p.add_argument("folder", nargs="?", type=Path, default=None)
    p.add_argument("--write", action="store_true")
    p.add_argument("--guards", action="store_true")
    a = p.parse_args()
    report(
        a.folder or check.OUT.with_name("guard-edits" if a.guards else "repeat-edits"),
        a.write,
        guards=a.guards,
    )
