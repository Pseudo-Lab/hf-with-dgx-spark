"""Render an accessible SVG from the paired, warm generation timings."""

import argparse
import math
import statistics as stats
from pathlib import Path

from record_checks.common import BASE, paired, read
from record_checks.generation import timings
from record_checks.operators import operators

LABELS = (
    ("single", "RMSNormGated"),
    ("linear", "정규화 + 선형 어텐션"),
    ("indexed", "정규화 + 희소 어텐션"),
    ("attention", "정규화 + 두 어텐션"),
    ("mix", "잔차와 게이트 추가"),
    ("suite", "전문가 연산 추가"),
    ("graph", "CUDA 그래프 추가"),
)
SERIES = (("short", "49토큰", "#175fa7"), ("code", "847토큰", "#a04712"))


def render(data):
    timings(data, True)
    effects = {
        (mode, key): paired(data[key]["runs"], "baseline", mode)
        for mode, _ in LABELS
        for key, _, _ in SERIES
    }
    low = min(0, *(entry["q1_pct"] for entry in effects.values()))
    high = max(0, *(entry["q3_pct"] for entry in effects.values()))
    step = max(1, math.ceil((high - low) / 9))
    left = math.floor(low / step) * step
    right = max(left + step, math.ceil(high / step) * step)
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="622" viewBox="0 0 1100 622" role="img" aria-labelledby="title desc">
<title id="title">Qwen 4의 32토큰 생성 시간 단축률</title>
<desc id="desc">GB10 한 대에서 원본 대비 각 경로의 단축률을 같은 순회 안에서 비교했다. 점은 중앙값, 가로선은 16쌍의 사분위 범위다.</desc>
<rect width="1100" height="622" fill="#f8fafc" rx="18"/>
<g font-family="Noto Sans CJK KR,Apple SD Gothic Neo,Malgun Gothic,sans-serif" fill="#182a41">
<text x="34" y="48" font-size="27" font-weight="700">32토큰 생성 시간 단축률</text>
<text x="34" y="80" font-size="16" fill="#526478">Qwen4-35B-A3B  ·  NVIDIA GB10  ·  PyTorch 원본 대비  ·  각 16쌍</text>
<rect x="22" y="437" width="1056" height="63" rx="8" fill="#e6f0f9"/>"""
    ]

    def x(value):
        return 240 + (value - left) / (right - left) * 550

    for tick in range(left, right + step, step):
        col = x(tick)
        stroke = "#8393a3" if tick == 0 else "#d4dfeb"
        svg.append(f'<path d="M{col:.1f} 137 V565" stroke="{stroke}"/>')
        svg.append(
            f'<text x="{col:.1f}" y="122" font-size="15" text-anchor="middle" fill="#506279">{tick}%</text>'
        )
    for j, (_, legend, color) in enumerate(SERIES):
        svg.append(
            f'<text x="{920 + 111 * j}" y="122" fill="{color}" font-weight="700" font-size="17" text-anchor="end">{legend} 입력</text>'
        )
    for i, (mode, label) in enumerate(LABELS):
        y = 159 + 62 * i
        svg.append(
            f'<text x="36" y="{y + 7}" font-size="18" font-weight="600">{label}</text>'
        )
        for j, (key, legend, color) in enumerate(SERIES):
            row = effects[mode, key]
            q1, median, q3 = (
                row[k] for k in ("q1_pct", "total_reduction_pct", "q3_pct")
            )
            h = y - 8 + 16 * j
            svg.append(f'''<g fill="{color}">
<title>{label} · {legend} 입력 · 중앙값 {median:.2f}% · 사분위 범위 {q1:.2f}~{q3:.2f}%</title>
<path d="M{x(q1):.2f} {h} H{x(q3):.2f}" stroke="{color}" stroke-width="5" stroke-linecap="round" opacity=".6"/>
<circle cx="{x(median):.2f}" cy="{h}" r="5"/>
<text x="{920 + 111 * j}" y="{y + 7}" text-anchor="end" font-size="19" font-weight="700">{median:.2f}%</text>
</g>''')
    svg.append("""<text x="36" y="600" font-size="15" fill="#526478">점은 중앙값, 선은 25~75 백분위 구간입니다. 모델 로딩, 초기 컴파일, CUDA 그래프 준비 시간은 제외했습니다.</text>
</g>
</svg>""")
    return "\n".join(svg) + "\n"


def render_attention(data):
    """Contrast individual GQA calls with the full-model chart."""
    operators(data)
    cells = {(1, r["keys"]): r for r in data["attention"]}
    cells.update({(r["batch"], r["keys"]): r for r in data["batch_attention"]})
    lengths = (49, 847, 2048, 4096, 8192)
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="582" viewBox="0 0 1100 582" role="img" aria-labelledby="title desc">
<title id="title">배치와 KV 길이에 따른 한 토큰 GQA 속도</title>
<desc id="desc">NVIDIA GB10에서 합성 입력으로 측정한 원본 대비 속도 배수와 호출 시간. 별표는 기본 설정에서 사용하지 않는 실험 경로다.</desc>
<rect width="1100" height="582" rx="18" fill="#f8fafc"/>
<g font-family="Noto Sans CJK KR,Apple SD Gothic Neo,Malgun Gothic,sans-serif" fill="#182a41">
<text x="34" y="47" font-size="27" font-weight="700">배치와 KV 길이에 따른 한 토큰 GQA 속도</text>
<text x="34" y="79" font-size="16" fill="#526478">NVIDIA GB10  ·  합성 입력  ·  속도 배수는 12쌍의 중앙값  ·  아래 숫자는 원본 → 전용 커널 시간(µs)</text>
<text x="35" y="131" font-size="16" font-weight="600" fill="#526478">배치 / 키 개수</text>"""
    ]
    for j, n in enumerate(lengths):
        svg.append(
            f'<text x="{249 + 182 * j}" y="131" font-weight="700" text-anchor="middle" font-size="18">{n:,}</text>'
        )
    for i, b in enumerate((1, 2, 3, 4, 8)):
        y = 148 + 74 * i
        svg.append(
            f'<text x="39" y="{y + 41}" font-size="19" font-weight="700">배치 {b}</text>'
        )
        for j, n in enumerate(lengths):
            row = cells[b, n]
            factor = row["paired_speedup"]
            x = 249 + 182 * j
            enabled = row.get("enabled", True)
            if not enabled:
                bg, fg = "#e7ebf0", "#405066"
            elif factor >= 5:
                bg, fg = "#094c5e", "#ffffff"
            elif factor >= 3:
                bg, fg = "#116978", "#ffffff"
            elif factor >= 2:
                bg, fg = "#9cdbd7", "#103d47"
            else:
                bg, fg = "#deefef", "#1d4556"
            note = "" if enabled else " *"
            time = f"{row['baseline_us']:.1f} → {row['candidate_us']:.1f}"
            svg.append(f'''<g text-anchor="middle" fill="{fg}">
<title>배치 {b} · 키 {n:,}개 · {factor:.2f}배 · {time} µs{note}</title>
<rect x="{x - 87}" y="{y}" width="174" height="67" rx="8" fill="{bg}"/>
<text x="{x}" y="{y + 29}" font-size="22" font-weight="700">{factor:.2f}×{note}</text>
<text x="{x}" y="{y + 53}" font-size="15">{time}</text>
</g>''')
    svg.append("""<text x="35" y="554" font-size="16" fill="#526478">* 회색 칸은 실험용 커널을 직접 측정했습니다. 배치 8에서 키가 1,024개를 넘으면 기본 설정은 PyTorch SDPA를 실행합니다.</text>
</g>
</svg>""")
    return "\n".join(svg) + "\n"


def render_batches(single, batches):
    """Show aggregate decode rate, never dividing it by the number of rows."""
    groups = {
        1: single["cases"]["short"],
        **{int(k): row for k, row in batches["cases"].items()},
    }
    modes = (
        ("baseline", "원본", "#425a76"),
        ("attention", "어텐션만", "#b55511"),
        ("default", "기본 설정", "#006f66"),
    )
    values = {
        (size, key): stats.median(r[key]["decode_tok_s"] for r in row["runs"])
        for size, row in groups.items()
        for key, _, _ in modes
    }
    step = max(1, math.ceil(max(values.values()) / 7))
    right = step * 7
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="613" viewBox="0 0 1100 613" role="img" aria-labelledby="title desc">
<title id="title">Qwen 4 전체 모델의 배치별 디코딩 처리량</title>
<desc id="desc">32토큰씩 생성할 때 모든 요청을 합한 초당 토큰 수다. 기존 RMSNormGated 패키지와 그래프 없이 각 경로를 여섯 번씩 측정했다.</desc>
<rect width="1100" height="613" rx="18" fill="#f8fafc"/>
<g font-family="Noto Sans CJK KR,Apple SD Gothic Neo,Malgun Gothic,sans-serif" fill="#182a41">
<text x="34" y="47" font-size="27" font-weight="700">전체 모델의 배치별 디코딩 처리량</text>
<text x="34" y="79" font-size="16" fill="#526478">Qwen4-35B-A3B  ·  NVIDIA GB10  ·  입력 49토큰까지 왼쪽 패딩  ·  각 32토큰 생성  ·  6회 중앙값</text>
<rect x="22" y="466" width="1056" height="76" rx="8" fill="#e2f3ef"/>
<text x="34" y="123" font-size="16" font-weight="600">토큰/초</text>"""
    ]

    def pos(v):
        return 143 + 538 * v / right

    for tick in range(0, right + 1, step):
        x = pos(tick)
        svg.append(
            f'<path d="M{x:.1f} 137 V537" stroke="#cbd9e8"/><text x="{x:.1f}" y="123" text-anchor="middle" font-size="15" fill="#526478">{tick}</text>'
        )
    for i, size in enumerate(sorted(groups)):
        y = 180 + i * 81
        svg.append(
            f'<text x="36" y="{y + 6}" font-weight="600" font-size="18">배치 {size}</text>'
        )
        for j, (key, label, color) in enumerate(modes):
            v = values[size, key]
            x = pos(v)
            offset = y + 16 * (j - 1)
            col = 817 + j * 111
            if i == 0:
                svg.append(
                    f'<text x="{col}" y="123" text-anchor="end" font-size="17" font-weight="700" fill="{color}">{label}</text>'
                )
            svg.append(f'''<g fill="{color}">
<title>배치 {size} · {label} · 초당 {v:.2f}토큰</title>
<rect x="143" y="{offset - 5}" width="{x - 143:.1f}" height="10" rx="4"/>
<text x="{col}" y="{y + 7}" text-anchor="end" font-weight="700" font-size="20">{v:.2f}</text>
</g>''')
    svg.append("""<text x="34" y="581" font-size="16" fill="#526478">모든 요청의 디코딩 처리량을 합했습니다. 기존 RMSNormGated 커널과 CUDA 그래프는 사용하지 않았습니다.</text>
</g>
</svg>""")
    return "\n".join(svg) + "\n"


def render_context(context):
    """Show each 32-step block, and isolate the SDPA change in the last row."""
    pairs = (
        ("baseline", "native_sdpa", "어텐션 5개 + PyTorch SDPA", "#4b6481"),
        ("baseline", "attention", "어텐션 5개 + 전용 GQA", "#145da0"),
        ("baseline", "default", "기본 설정", "#007466"),
        ("native_sdpa", "attention", "전용 GQA만 바꾼 효과", "#a94705"),
    )
    runs = context["runs"]
    if len(runs) != 24 or any(r["steps"] != 32 for r in runs):
        raise ValueError("Incomplete long context timings")
    values = [
        [100 * (1 - row[b]["total_ms"] / row[a]["total_ms"]) for row in runs]
        for a, b, _, _ in pairs
    ]
    lo = min(0, math.floor(min(map(min, values)) / 5) * 5)
    hi = max(0, math.ceil(max(map(max, values)) / 5) * 5)
    step = max(5, 5 * math.ceil((hi - lo) / 35))
    hi = lo + step * max(1, math.ceil((hi - lo) / step))

    def pos(x):
        return 304 + (x - lo) * 538 / (hi - lo)

    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="576" viewBox="0 0 1100 576" role="img" aria-labelledby="title desc">
<title id="title">32,768토큰 입력 후 전체 모델의 디코딩 시간 단축률</title>
<desc id="desc">첫 세 행은 PyTorch 원본이 기준이다. 마지막 행은 다른 어텐션 기능을 고정하고 한 토큰 GQA만 교체했다. 24개 구간의 단축률과 중앙값을 보여 준다.</desc>
<rect width="1100" height="576" rx="18" fill="#f8fafc"/>
<g font-family="Noto Sans CJK KR,Apple SD Gothic Neo,Malgun Gothic,sans-serif" fill="#182a41">
<text x="34" y="47" font-size="27" font-weight="700">32,768토큰 입력 후 전체 모델의 디코딩 시간 단축률</text>
<text x="34" y="79" font-size="16" fill="#526478">Qwen4-35B-A3B  ·  NVIDIA GB10  ·  경로마다 독립된 캐시  ·  32단계씩 24개 구간을 같은 위치에서 비교</text>
<rect x="22" y="396" width="1056" height="88" rx="9" fill="#fbeee4"/>
<text x="34" y="125" font-size="16" fill="#526478">원본 대비</text>
<text x="1054" y="125" font-size="16" text-anchor="end" fill="#526478">중앙값</text>"""
    ]
    for tick in range(lo, hi + 1, step):
        x = pos(tick)
        color = "#8394a8" if tick == 0 else "#cad5e0"
        svg.append(f'''<path d="M{x:.1f} 140 V471" stroke="{color}"/>
<text x="{x:.1f}" y="125" text-anchor="middle" font-size="15" fill="#526478">{tick}%</text>''')
    for i, ((_, _, label, color), row) in enumerate(zip(pairs, values, strict=True)):
        y = 181 + 86 * i
        q1, med, q3 = stats.quantiles(row, method="inclusive")
        svg.append(f'''<text x="34" y="{y + 6}" font-size="18" font-weight="600" fill="{color}">{label}</text>
<text x="1054" y="{y + 7}" text-anchor="end" font-size="23" font-weight="700" fill="{color}">{med:.2f}%</text>
<g fill="{color}">''')
        for j, v in enumerate(row):
            end = runs[j]["cache"]["end"]
            svg.append(
                f'''<circle cx="{pos(v):.2f}" cy="{y - 23 + (j % 6) * 6}" r="3.9" opacity="0.48"><title>구간 {j + 1} · KV 길이 {end:,}까지 · {v:.2f}%</title></circle>'''
            )
        svg.append(f'''<path stroke="{color}" stroke-linecap="round" stroke-width="6" d="M{pos(q1):.2f} {y + 21} H{pos(q3):.2f}"><title>중간 50% · {q1:.2f}~{q3:.2f}%</title></path>
<circle cx="{pos(med):.2f}" cy="{y + 21}" r="6" stroke="#ffffff" stroke-width="2"/>
</g>''')
    svg.append("""<text x="34" y="518" font-size="16" fill="#526478">작은 점은 구간별 단축률입니다. 아래 선은 25~75백분위 구간, 큰 점은 중앙값입니다.</text>
<text x="34" y="547" font-size="16" fill="#874408">마지막 행의 기준은 첫 행입니다. 다섯 기능을 고정하고 한 토큰 PyTorch SDPA를 전용 GQA로 바꿨습니다.</text>
</g>
</svg>""")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=BASE / "attention")
    folder = parser.parse_args().folder
    (folder / "latency.svg").write_text(render(read(folder / "timings.json")))
    (folder / "gqa.svg").write_text(render_attention(read(folder / "operators.json")))

    (folder / "batch.svg").write_text(
        render_batches(read(folder / "standalone.json"), read(folder / "batches.json"))
    )
    (folder / "context.svg").write_text(render_context(read(folder / "context.json")))
