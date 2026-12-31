"""Reproducible 8 x 8 maps of all six-switch effects on KMMLU."""

import argparse
import csv
import io
from html import escape
from pathlib import Path

import evidence as ev
import sensitivity

TITLES = (
    ("first", "첫 토큰 정답 수", True),
    ("choice", "A–D로 제한한 정답 수", True),
    ("other", "첫 토큰이 A–D 외인 문항 수", False),
    ("mean_kl", "원본에서 후보로의 평균 KL (nat)", False),
)
ROW = (1, 2, 32)
COL = (4, 8, 16)


def mask(bits, indices):
    return sum(v for i, v in enumerate(bits) if indices & (1 << i))


def table(results):
    data = io.StringIO()
    writer = csv.writer(data, lineterminator="\n")
    factors = list(results["groups"])
    writer.writerow(["mask", *factors, *[t[0] for t in TITLES]])
    for i, r in enumerate(results["conditions"]):
        writer.writerow(
            [i, *[int(f in r["lossy"]) for f in factors], *[r[k] for k, _, _ in TITLES]]
        )
    return data.getvalue()


def shade(amount):
    # Sequential palette with higher contrast at the worse end of each map.
    a, b = (238, 246, 244), (12, 77, 96)
    return "#" + "".join(
        f"{round(i + (j - i) * amount):02x}" for i, j in zip(a, b, strict=True)
    )


def render(results):
    data = results["conditions"]
    width, height = 1256, 1022
    navy, muted = "#132f47", "#466276"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">',
        '<title id="t">Qwen 4 양자화 부위 64개 조합과 KMMLU 결과</title>',
        '<desc id="d">행은 출력 헤드, n-gram 표, 라우팅 전문가 조합이고 열은 두 어텐션과 잔차 투영 조합이다. 각 표에서 더 진할수록 손실이 크다. 원자료는 factors.csv에 있다.</desc>',
        '<g font-family="DejaVu Sans, Noto Sans CJK KR, Apple SD Gothic Neo, sans-serif">',
    ]

    def box(x, y, w, h, fill):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}"/>'
        )

    def label(x, y, message, *, color=navy, size=17, heavy=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-weight="{700 if heavy else 400}" font-size="{size}">{escape(str(message))}</text>'
        )

    box(0, 0, width, height, "#fafcfd")
    label(
        32, 43, "Qwen 4에서 어느 가중치를 압축할 때 답이 달라졌나", size=30, heavy=True
    )
    label(
        32,
        79,
        "단일 GB10  ·  한국어 객관식 250문항  ·  같은 질문에 여섯 부위를 각각 무손실 또는 저비트로 설정",
        color=muted,
        size=20,
    )
    label(
        32,
        116,
        "행     H  출력 헤드      P  n-gram 임베딩 표      E  라우팅 전문가",
        heavy=True,
        size=18,
    )
    label(
        32,
        145,
        "열     G  Gated DeltaNet      Q  QSA      C  잔차 혼합 투영 (HC)",
        heavy=True,
        size=18,
    )
    label(1224, 117, "기호가 있으면 저비트", color=muted, anchor="end")
    label(1224, 146, "각 표 안에서 진할수록 손실이 큼", color=muted, anchor="end")
    for ix, (key, title, high_good) in enumerate(TITLES):
        x = 30 + (ix % 2) * 613
        y = 175 + (ix // 2) * 398
        values = [r[key] for r in data]
        best, worst = (
            (max(values), min(values)) if high_good else (min(values), max(values))
        )
        label(x, y + 27, title + ("  ↑" if high_good else "  ↓"), size=21, heavy=True)
        for c, cols in enumerate(("–", "G", "Q", "GQ", "C", "GC", "QC", "GQC")):
            label(
                x + 88 + c * 66,
                y + 59,
                cols,
                color=muted,
                heavy=True,
                size=16,
                anchor="middle",
            )
        for j, row in enumerate(("–", "H", "P", "HP", "E", "HE", "PE", "HPE")):
            top = y + 70 + j * 38
            label(x + 45, top + 23, row, color=muted, heavy=True, size=16, anchor="end")
            for c in range(8):
                idx = mask(ROW, j) | mask(COL, c)
                value = values[idx]
                amount = (value - best) / (worst - best) if best != worst else 0
                ink = "white" if amount >= 0.59 else "#092833"
                box(x + 56 + c * 66, top, 64, 36, shade(amount))
                label(
                    x + 88 + c * 66,
                    top + 24,
                    f"{value:.3f}" if key == "mean_kl" else value,
                    color=ink,
                    size=16 if key == "mean_kl" else 18,
                    heavy=idx in (0, 63),
                    anchor="middle",
                )
    label(
        32,
        995,
        "각 표의 왼쪽 위는 원본, 오른쪽 아래는 compact-fast입니다. 네 표는 각기 다른 눈금을 사용합니다.",
        color=muted,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "folder", type=Path, nargs="?", default=ev.OUT.parent / "sensitivity"
    )
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--write", action="store_true")
    a = cli.parse_args()
    full = sensitivity.summary(ev.read(a.folder / "isolate.json"), a.records)
    ev.check(
        ev.read(a.folder / "sensitivity.json") == full, "Stale sensitivity measurements"
    )
    for name, source in (("factors.csv", table(full)), ("factors.svg", render(full))):
        path = a.folder / name
        if a.write:
            path.write_text(source)
        ev.check(path.read_text() == source, f"Stale {name}")
