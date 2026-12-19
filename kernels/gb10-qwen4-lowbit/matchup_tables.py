"""Refresh the four public tables from matchup.json. Run matchup.py first."""

import argparse
import json
import re
from pathlib import Path

from matchup_chart import label

REPORT = Path(__file__).resolve().parents[2] / "reports" / "qwen4-gb10"
RESULT = "gb10-01/matchup.json"
STOCK = "Transformers"
GGUF = "llama.cpp Q4"


def tables(data, doc):
    rows = data["modes"]
    order = sorted(rows, key=lambda k: (-rows[k]["wall"], k))
    kinds = {}
    for k in order:
        if k != STOCK:
            kinds.setdefault(rows[k]["kind"], k)
    target = kinds["original"]
    remote = kinds["external"]
    q = data["comparisons"][target][remote]["decode_tok_s"]

    def link(k):
        return f"[{label(k)}](gb10-01/{rows[k]['file']})"

    top = [
        (
            f"**{len(rows)}개 실행 경로**에서 한 번에 한 요청씩 같은 입력 ID로 비교했다. "
            "첫 토큰을 기다린 시간까지 포함해 각 그룹의 처리량이 가장 높았던 결과를 요약했다.\n"
        )
    ]
    for kind, title in [
        ("original", "원본과 로짓을 검증한 경로"),
        ("external", "외부 구현"),
        ("weight-only", "KREW 저비트"),
    ]:
        key = kinds[kind]
        a = rows[key]
        top.append(
            f"- **{title}**에서 {link(key)}의 전체 처리량은 **{a['wall']:.2f}토큰/초**였다. "
            f"디코딩 중앙값은 {a['decode']:.2f}토큰/초, 한국어 첫 줄 정답은 {a['kmmlu']}개, JSON 정답은 {a['json']}개였다."
        )
    top.extend(
        [
            "",
            (
                f"공개 12문항에서 {label(target)}의 디코딩 속도는 {label(remote)} 대비 질문별 중앙값 "
                f"**{q['median']:.3f}배**였다. 12문항 중 {q['wins']}문항에서 더 빨랐다. "
                "저비트 목표 모델은 원본과 답이 달라질 수 있다. 구현마다 체크포인트, 반올림 순서와 시간 기록 위치가 다르다. "
                "이 표로 개별 커널의 우열이나 모든 공개 엔진 중 순위를 판단할 수는 없다. 연산 자체의 전후 비교는 [같은 데이터를 넣은 56개 조건](operators.md)에 있다."
            ),
        ]
    )
    start, tail = doc.split("<!-- comparison summary -->")
    _, end = tail.split("<!-- end comparison summary -->")
    doc = (
        start
        + "<!-- comparison summary -->\n"
        + "\n".join(top)
        + "\n<!-- end comparison summary -->"
        + end
    )
    overview, pairs, kinds, fixed = [], [], [], []
    for k in order:
        s = rows[k]
        bits = s["text_bpw"]
        num = "–" if bits is None else f"{bits:.3f}"
        ids = s["same_ids"] if s["same_ids"] is not None else "–"
        overview.append(
            f"| {link(k)} | {num} | {s['ttft_ms']:.1f} | {s['decode']:.2f} | {s['wall']:.2f} | {s['at_limit']} | {ids} | {s['kmmlu']} | {s['json']} |"
        )
        categories = " | ".join(
            f"{s['tasks'][c]['decode']:.2f}"
            for c in ("prose", "code", "json", "reason")
        )
        kinds.append(f"| {label(k)} | {categories} |")
        a, b = s["short"], s["code"]
        stable = " / ".join("같음" if m["stable"] else "다름" for m in (a, b))
        fixed.append(
            f"| {label(k)} | {a['decode_tok_s']:.2f} / {b['decode_tok_s']:.2f} | {a['total_ms'] / 1000:.3f} / {b['total_ms'] / 1000:.3f} | {stable} |"
        )

    profiles = {}
    for k in order:
        if k.startswith("KREW/"):
            profiles.setdefault(k.split("/")[1], k)
    for profile in sorted(profiles, key=lambda k: (k != "lossless-plus", k)):
        k = profiles[profile]
        for base in dict.fromkeys((remote, STOCK, GGUF)):
            p = data["comparisons"][k][base]
            f = p["decode_tok_s"]
            x, y = f["omit_one"]
            a, b = rows[k], rows[base]
            pairs.append(
                f"| {label(k)} | {label(base)} | {f['median']:.3f} | {x:.3f}–{y:.3f} | {f['wins']}/12 | {p['e2e_tok_s']['median']:.3f} | {a['kmmlu'] - b['kmmlu']} / {a['json'] - b['json']} |"
            )

    for head, items in [
        ("경로 | 텍스트 비트", overview),
        ("KREW | 대조군", pairs),
        ("경로 | 산문", kinds),
        ("경로 | 디코딩", fixed),
    ]:
        pattern = rf"^(\| {re.escape(head)}[^\n]*\n\| ---[^\n]*\n)(?:\|[^\n]*\n)+"
        doc, count = re.subn(
            pattern,
            lambda m, items=items: m[1] + "\n".join(items) + "\n",
            doc,
            flags=re.MULTILINE,
        )
        if count != 1:
            raise ValueError(f"Missing or repeated table {head}")
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    path = REPORT / "matchup.md"
    text = tables(json.loads((REPORT / RESULT).read_text()), path.read_text())
    if args.write:
        path.write_text(text)
    if path.read_text() != text:
        raise SystemExit("Stale matchup tables")
