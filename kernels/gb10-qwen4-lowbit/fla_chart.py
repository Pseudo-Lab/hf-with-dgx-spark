"""Show how often the greedy choice changes at the same 128 token positions."""

import argparse
from pathlib import Path

import evidence as ev

ARMS = (
    ("krew", "KREW"),
    ("norm_only", "정규화 뒤만"),
    ("weight_only", "가중치 뒤만"),
    ("late", "마지막에만"),
    ("fla", "FLA v3"),
)
PALETTE = ("#1b786e", "#a6c6e2", "#b63e27")


def render(data):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1112" height="662" viewBox="0 0 1112 662" role="img" aria-labelledby="t d">',
        '<title id="t">Qwen 4가 같은 문맥을 읽은 뒤 고른 다음 토큰</title>',
        '<desc id="d">각 칸은 원본 토큰을 앞에 둔 한 위치다. 선택이 달라져도 다음 위치에서는 다시 원본 이력을 읽는다. 오른쪽은 원본과 선택이 달랐던 위치 수다.</desc>',
        '<rect width="1112" height="662" fill="#f7fafc"/>',
        '<g font-family="Noto Sans CJK KR, Noto Sans KR, sans-serif">',
    ]

    def label(x, y, s, size=16, bold=False, anchor="start", color="#182f49"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{s}</text>'
        )

    def bar(x, y, w, h, color):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    label(28, 43, "같은 문맥을 읽은 Qwen 4의 다음 토큰 선택", 26, True)
    label(
        28,
        76,
        "왼쪽부터 128개 위치를 읽습니다. 각 위치 앞에는 Transformers BF16이 생성한 토큰을 넣었습니다.",
        17,
    )
    for x, tag, c in zip(
        (29, 296, 582),
        ("전체 로짓과 선택 일치", "로짓 차이, 토큰 일치", "다른 토큰 선택"),
        PALETTE,
        strict=True,
    ):
        bar(x, 100, 15, 15, c)
        label(x + 24, 114, tag, 15, True)
    label(1083, 114, "변경 위치 수", 15, True, "end")
    for j, (key, name) in enumerate(
        (("short", "한국어 질문 · 입력 49토큰"), ("code", "코드 설명 · 입력 847토큰"))
    ):
        y = 166 + 231 * j
        label(28, y, name, 19, True)
        rec = data["cases"][key]
        base = rec["predictions"]["torch"]["output"]
        ev.check(base == rec["history"] and len(base) == 128, "Unpaired replay")
        for a, (tag, desc) in enumerate(ARMS):
            top = y + 17 + 32 * a
            tokens = rec["predictions"][tag]["output"]
            bits = rec["distances"][tag]["bits"]
            mismatch = 0
            for i, (x, t, diff) in enumerate(zip(base, tokens, bits, strict=True)):
                ev.check(
                    0 <= diff <= ev.V and (diff or x == t),
                    "Different IDs without a changed logit",
                )
                state = 2 if x != t else int(bool(diff))
                mismatch += x != t
                bar(192 + 6 * i, top, 5, 21, PALETTE[state])
            label(28, top + 17, desc, 16, tag == "fla")
            label(1083, top + 17, f"{mismatch} / 128", 16, True, "end")
        for n in (1, 32, 64, 96, 128):
            label(195 + 6 * (n - 1), y + 195, str(n), 14, False, "middle", "#4a5e71")
    label(
        28,
        637,
        "가운데 세 줄은 중간 BF16 반올림 위치를 바꾼 실험입니다. 토큰을 고를 때는 두 종료 ID를 제외했습니다.",
        15,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ev.OUT.parent / "hf-fla")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    raw = render(ev.read(a.folder / "replay.json")).encode()
    path = a.folder / "greedy.svg"
    if a.write:
        path.write_bytes(raw)
    ev.check(path.read_bytes() == raw, "Stale gate chart")
