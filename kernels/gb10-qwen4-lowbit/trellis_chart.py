"""Summarize one-time model conversion and paired answer quality on distinct axes."""

from html import escape

import evidence as ev


def render(data):
    pair = data["pairs"]["channel-3/trellis-fit3"]["answers"]
    ref = data["pairs"]["reference/trellis-fit3"]["answers"]
    change = data["combined"]
    base, rust = [change[k] / 2e9 for k in ("base_ns", "rust_ns")]
    text = "#142F40"
    muted = "#415E70"
    green = "#007066"
    blue = "#255EAA"
    orange = "#994615"
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="724" viewBox="0 0 1160 724" role="img" aria-labelledby="title desc">',
        '<title id="title">3비트 가중치 변환에 걸린 시간과 모델별 정답률</title>',
        f'<desc id="desc">같은 trellis-fit3을 만드는 시간은 기존 {base:.2f}초, CUDA Rust {rust:.2f}초다. 아래는 원본 BF16, channel-3, trellis-fit3의 첫 토큰, 제한 선택지와 JSON의 정답률이다. 마지막 열은 두 양자화 설정 사이의 정답률 차이와 짝지은 95% 구간이다.</desc>',
        '<rect width="1160" height="724" fill="#ffffff"/>',
        '<g font-family="Noto Sans CJK KR, Noto Sans KR, Apple SD Gothic Neo, Malgun Gothic, sans-serif">',
    ]

    def label(x, y, value, px=16, ink=text, weight=400, anchor="start"):
        items.append(
            f'<text x="{x}" y="{y}" font-size="{px}" fill="{ink}" font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>'
        )

    def rect(x, y, w, h, color, r=0):
        items.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{color}"/>'
        )

    rect(30, 25, 6, 31, green, 3)
    label(52, 51, "같은 2.998비트 모델을 처음 만드는 시간", 26, text, 700)
    label(1126, 48, "GB10    /    Qwen4-35B-A3B", 17, muted, 600, "end")
    label(
        32,
        87,
        "네 프로세스에서 같은 압축 결과를 확인했다.  아래 막대는 변환기를 두 번씩 실행한 평균이다.",
        17,
        muted,
    )
    for i, (name, val, color) in enumerate(
        (("기존 변환기", base, muted), ("CUDA Rust", rust, green))
    ):
        y = 113 + 43 * i
        label(33, y + 20, name, 17, color, 700)
        rect(190, y, 517, 24, "#EEF3F5", 3)
        rect(190, y, 517 * val / max(base, rust), 24, color, 3)
        label(810, y + 20, f"{val:.2f}초", 18, color, 700, "end")
    rect(847, 107, 276, 84, "#EAF6F2", 10)
    label(985, 144, f"{change['speedup']:.2f}배", 29, green, 700, "middle")
    label(985, 173, "최초 변환 처리율", 16, green, 600, "middle")

    rect(30, 217, 1094, 1, "#C6D5DF")
    rect(30, 245, 6, 31, blue, 3)
    label(52, 271, "가중치 형식에 따른 정답률", 26, text, 700)
    label(1124, 268, "전체 문항 중 정답 비율    /    0~100%", 16, muted, 500, "end")
    legend = (("원본 BF16", muted), ("channel-3", orange), ("trellis-fit3", green))
    for idx, (title, color) in enumerate(legend):
        rect(190 + 178 * idx, 301, 14, 14, color, 2)
        label(212 + 178 * idx, 315, title, 16, color, 700)
    label(964, 308, "trellis-fit3 − channel-3", 17, blue, 700, "middle")
    label(964, 331, "차이와 짝지은 95% 구간 (%p)", 15, muted, 400, "middle")
    for k, (name, metric) in enumerate(
        (("첫 토큰", "first"), ("선택지 A~D", "restricted"), ("JSON 배열", "json"))
    ):
        row = pair[metric]
        baseline = ref[metric]
        n = row["n"]
        ev.check(
            (n, row["correct"]) == (baseline["n"], baseline["correct"])
            and n in (32, 250),
            "Different test sets",
        )
        y = 350 + k * 102
        label(33, y + 32, name, 18, text, 700)
        label(33, y + 57, f"{n}문항", 16, muted)
        for j, num in enumerate((baseline["before"], row["before"], row["correct"])):
            hue = legend[j][1]
            top = y + 26 * j
            rect(190, top, 480, 16, "#EEF3F5", 2)
            rect(190, top, 480 * num / n, 16, hue, 2)
            label(774, top + 15, f"{100 * num / n:.1f}%", 17, hue, 700, "end")
        rect(804, y - 1, 320, 72, "#F3F7FA", 7)
        label(964, y + 28, f"{row['delta_pp']:+.1f}", 22, blue, 700, "middle")
        lo, hi = row["interval_pp"]
        label(964, y + 55, f"{lo:+.1f}  ~  {hi:+.1f}", 17, muted, 500, "middle")
    label(
        33,
        689,
        "변환기를 바꿔도 282개 과제의 출력은 같았다.  정답률은 서로 다른 가중치를 사용한 세 모델에서 비교했다.",
        16,
        muted,
    )
    items.append("</g></svg>")
    return "\n".join(items) + "\n"
