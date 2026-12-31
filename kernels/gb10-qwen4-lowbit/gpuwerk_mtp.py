"""Render the effect of enabling MTP within each GB10 server and workload."""

import argparse
from html import escape

from gpuwerk_loads import OUT, check, inspect

ROWS = [
    ("vllm-qwen4-fp8", "FP8", "12/06  ·  vLLM"),
    ("lcpp-qwen4-q4", "Q4_K_M", "12/06  ·  llama.cpp"),
    ("lcpp-qwen4-q4km", "Q4_K_M", "12/13  ·  llama.cpp"),
    ("lcpp-qwen4-gsq-iq2-s", "GSQ  IQ2_S", "12/13  ·  llama.cpp"),
    ("lcpp-qwen4-gsq-iq3-s", "GSQ  IQ3_S", "12/13  ·  llama.cpp"),
    ("lcpp-qwen4-gsq-iq3-xxs", "GSQ  IQ3_XXS *", "12/13  ·  llama.cpp"),
]


def draw(data):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="638" viewBox="0 0 1160 638" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen4-35B-A3B에서 동시 요청 수에 따라 달라지는 MTP의 효과</title>',
        '<desc id="desc">같은 서버와 날짜의 전체 처리량을 비교했다. 한 요청에서는 모두 증가했다. 동시 16개에서 Q4_K_M 두 결과와 IQ3_S는 감소했다. 동시 32개는 FP8에서만 비교했다.</desc>',
        '<rect width="1160" height="638" rx="16" fill="#f8fafc"/>',
        '<g font-family="Noto Sans CJK KR,Apple SD Gothic Neo,sans-serif" fill="#172939">',
    ]

    def text(x, y, label, size=16, weight=500, color="#182e42", align="start"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(label)}</text>'
        )

    def rect(x, y, w, h, color, r=3):
        parts.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{color}"/>'
        )

    text(36, 49, "한 번에 요청을 몇 개 처리할 때 초안이 도움이 될까?", 28, 700)
    text(
        37,
        84,
        "Qwen4-35B-A3B   /   GB10 한 대   /   MTP를 켰을 때 첫 토큰을 포함한 전체 처리량 변화",
        17,
        500,
        "#40576b",
    )
    text(37, 133, "가중치와 실행기", 17, 650)
    for j, width in enumerate([1, 4, 16, 32]):
        text(268 + j * 214 + 95, 133, f"동시 {width}개", 17, 700, "#203d54", "middle")
    rect(36, 145, 1088, 1, "#a3b1c0", 0)
    for i, (key, label, server) in enumerate(ROWS):
        y = 150 + i * 65
        d = data[key]
        on = data[key + ("-mtp3" if key.startswith("vllm") else "-mtp")]
        check(d.keys() == on.keys(), "Unpaired server")
        if not i % 2:
            rect(31, y, 1098, 63, "#edf3f6")
        text(45, y + 27, label, 19, 700)
        text(45, y + 50, server, 14, 500, "#546b7e")
        for j, width in enumerate(["1", "4", "16", "32"]):
            x = 268 + j * 214
            if width not in d:
                text(x + 95, y + 38, "미측정", 15, 500, "#64778a", "middle")
                continue
            check(d[width]["tokens"] == on[width]["tokens"], "Different output totals")
            change = 100 * (on[width]["pooled_rate"] / d[width]["pooled_rate"] - 1)
            check(-12 < change < 76 and abs(change) >= 0.05, "Update chart scale")
            color = "#006c69" if change > 0 else "#a03d15"
            zero = x + 28
            bar = change * 1.40
            rect(zero + min(0, bar), y + 25, abs(bar), 13, color, 1)
            rect(zero - 0.5, y + 16, 1, 31, "#8c9bac", 0)
            text(
                x + 200,
                y + 38,
                f"{change:+.1f}%".replace("-", "−"),
                17,
                700,
                color,
                "end",
            )
    rect(36, 546, 1088, 1, "#a3b1c0", 0)
    text(
        36,
        578,
        "* IQ3_XXS는 초안을 끈 실행에서 다른 작업의 영향이 보고됐다. 전체 관측치를 유지했다.",
        16,
        500,
        "#526677",
    )
    text(
        36,
        607,
        "GPUwerk 2026.12.06 DGX Spark 및 12.13 ASUS Ascent GX10 공개 기록. 각 설정의 생성 토큰 합 ÷ 경과 시간 합으로 비교했다.",
        15,
        500,
        "#526677",
    )
    parts.extend(["</g>", "</svg>"])
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = draw(inspect(OUT))
    file = OUT / "mtp.svg"
    if a.write:
        file.write_text(result)
    check(file.read_text() == result, "Stale GPUwerk comparison")
    print("Checked MTP effect for 19 within-server comparisons")
