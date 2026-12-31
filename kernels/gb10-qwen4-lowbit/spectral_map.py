"""Rebuild the projection allocation diagram from the audited summary."""

import argparse
import json

import evidence as ev
import spectral_check as check
from blend_plan import widths

LABELS = {
    "channel4": "Channel4",
    "variance": "분산",
    "tail10": "스펙트럼 10%",
    "tail5": "스펙트럼 5%",
    "tail20": "스펙트럼 20%",
}


def draw(summary):
    ev.check(summary.keys() == LABELS.keys(), "Missing allocation")
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 456" role="img" aria-labelledby="heading note">',
        '<title id="heading">Qwen4 전문가 가중치의 비트 배분</title>',
        '<desc id="note">40개 층에서 3비트를 쓴 위치에 점을 찍었다. 상위 10% 방식은 0~10층에, Channel4는 14~39층의 게이트와 상향 투영에만 3비트를 썼다.</desc>',
        '<rect width="1120" height="456" rx="12" fill="#fff"/>',
        '<g font-family="Noto Sans CJK KR,Apple SD Gothic Neo,Malgun Gothic,sans-serif" font-size="14" fill="#172945">',
    ]
    put = lines.append

    def cell(x, y, bits):
        color = "#066c66" if bits == 3 else "#dfe6ef"
        put(f'<rect x="{x}" y="{y}" width="17" height="16" rx="3" fill="{color}"/>')
        if bits == 3:
            put(f'<circle cx="{x + 8.5}" cy="{y + 8}" r="2.7" fill="#fff"/>')

    put(
        '<text x="26" y="39" font-size="23" font-weight="700">어느 층의 전문가에 3비트를 썼나</text>'
    )
    for x, bits, label in ((845, 3, "W3 · 3비트"), (975, 4, "P4 · 4비트")):
        cell(x, 22, bits)
        put(f'<text x="{x + 24}" y="36">{label}</text>')
    put('<text x="26" y="85">배분 방법</text><text x="164" y="85">투영</text>')
    put('<text x="1070" y="85" text-anchor="middle">W3 층 수</text>')
    put('<g text-anchor="middle" font-size="12">')
    for i in range(40):
        weight = "bold" if i % 5 == 0 else "normal"
        put(f'<text x="{244.5 + 20 * i}" y="85" font-weight="{weight}">{i}</text>')
    put("</g>")
    for j, (name, label) in enumerate(LABELS.items()):
        row = summary[name]
        layout = widths(row["mask"])
        top = 99 + j * 64
        if name == check.plan.PRIMARY:
            put(
                f'<rect x="14" y="{top}" width="1092" height="64" rx="6" fill="#e6f6f2"/>'
            )
        put(f'<path d="M22 {top}H1098" stroke="#c6d1de"/>')
        put(f'<text x="26" y="{top + 37}" font-weight="bold">{label}</text>')
        for side, category in enumerate(("게이트·상향", "하향")):
            y = top + 13 + 23 * side
            put(f'<text x="213" y="{y + 13}" text-anchor="end">{category}</text>')
            values = [pair[side] for pair in layout]
            count = values.count(3)
            ev.check(count == row["w3"][side], "Wrong layer count")
            for k, bits in enumerate(values):
                cell(236 + k * 20, y, bits)
            put(
                f'<text x="1070" y="{y + 13}" text-anchor="middle" font-weight="bold">{count}</text>'
            )
    put('<path d="M22 419H1098" stroke="#c6d1de"/>')
    put(
        '<text x="26" y="443" font-size="13">각 칸은 한 층의 전문가 256개에 적용된다. 0~39는 디코더의 층 번호다.</text>'
    )
    return "\n".join([*lines, "</g>", "</svg>", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    raw = draw(json.loads((check.OUT / "summary.json").read_text()))
    dest = check.OUT / "allocation.svg"
    if a.write:
        dest.write_text(raw)
    ev.check(dest.read_text() == raw, "Stale projection map")


if __name__ == "__main__":
    main()
