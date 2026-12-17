"""Visualize 450 serial requests, with a separate count for exact sequences."""

import argparse
import csv
from math import isclose
from pathlib import Path

import evidence as ev

NAMES = {
    "attn-proj": "KREW · 무손실",
    "ring-mid": "KREW · W3",
    "parity-h16": "KREW · H16",
    "sparkles-base": "Sparkles · 기본",
    "sparkles-mtp": "Sparkles · MTP",
    "sparkles-df": "Sparkles · DFlash2",
}


def render(src):
    rows = {(r["mode"], r["task"]): r for r in csv.DictReader(src)}
    colors = ("#3363a8", "#138579", "#dfa144")
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1070 496" role="img" aria-labelledby="t d">',
        '<title id="t">GB10 한 대의 Qwen 4 답변 시간과 원본 일치 수</title>',
        '<desc id="d">한국어 객관식 250개와 두 언어의 수학 각 100개를 순차 처리했다. 오른쪽 두 열은 정답 수와 BF16과 생성 ID가 같은 응답 수다.</desc>',
        '<rect width="1070" height="496" fill="#f9fbfd"/>',
        '<g font-family="Noto Sans KR, Noto Sans CJK KR, sans-serif">',
    ]

    def label(x, y, value, size=16, accent=False, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="#19304b" font-weight="{700 if accent else 400}" text-anchor="{anchor}">{value}</text>'
        )

    label(26, 42, "Qwen 4  ·  450개 답변을 마치기까지 걸린 시간", 25, True)
    for i, title in enumerate(("KMMLU 250", "한국어 수학 100", "영어 수학 100")):
        x = 227 + 171 * i
        out.append(f'<rect x="{x}" y="70" width="13" height="13" fill="{colors[i]}"/>')
        label(x + 21, 82, title, 15)
    for i in range(5):
        x = 227 + i * 130
        out.append(f'<path d="M{x} 123v300" stroke="#d3dfe9"/>')
        label(x, 114, f"{i * 100}초", 14, anchor="middle")
    for x, name, anchor in (
        (26, "실행 조건", "start"),
        (890, "정답", "end"),
        (1039, "원본 ID 일치", "end"),
    ):
        label(x, 114, name, 16, True, anchor)
    for i, (name, title) in enumerate(NAMES.items()):
        y = 149 + i * 49 + 10 * (i >= 3)
        label(26, y + 6, title, 18, True)
        parts = [
            float(rows[name, key]["wall_seconds"]) for key in ("kmmlu", "ko", "en")
        ]
        total = rows[name, "all"]
        ev.check(
            int(total["questions"]) == 450
            and all(t > 0 for t in parts)
            and sum(parts) < 420
            and isclose(sum(parts), float(total["wall_seconds"])),
            "Inconsistent wall times",
        )
        x = 227
        for c, t in zip(colors, parts, strict=True):
            out.append(
                f'<rect x="{x:.2f}" y="{y - 12}" width="{t * 1.3:.2f}" height="24" fill="{c}"/>'
            )
            x += t * 1.3
        label(f"{x + 8:.2f}", y + 6, f"{sum(parts):.1f}초", 16, True)
        label(890, y + 6, total["correct"], 18, True, "end")
        label(1039, y + 6, total["matching_sequences"], 18, False, "end")
    label(
        26,
        464,
        "첫 토큰을 기다린 시간과 오답 소요 시간을 포함했다. Transformers 원본은 2,295.3초에 306개를 맞혔다.",
        16,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ev.OUT.parent / "sparkles")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    with (a.folder / "summary.csv").open(newline="") as f:
        contents = render(f).encode()
    path = a.folder / "answers.svg"
    if a.write:
        path.write_bytes(contents)
    ev.check(path.read_bytes() == contents, "Stale Sparkles chart")
