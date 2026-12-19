"""Plot medians and the range of all three runs, keeping HTTP and local rows apart."""

import argparse
from html import escape
from pathlib import Path
from statistics import median

import spark_local_check as check

STRICT = "qwen4-35b-a3b-sparkqwen-strict-093"
NAMES = (
    (check.fidelity.EXACT, "BF16 무손실"),
    ("ring-mid", "순환형 W3"),
    ("channel4", "Channel4"),
)
LEVELS = tuple(map(str, check.LEVELS))


def records(folder):
    table = check.ev.read(folder / "summary.json")
    reference = check.ev.read(folder / "reference.json")
    peers = check.peers()
    data = []
    for profile, name in NAMES:
        row = check.ev.read(folder / (profile + ".json"))
        levels = check.summary(row)
        check.ev.check(
            levels == table[profile]["levels"]
            and all(
                v == table[profile][k] for k, v in check.compare(row, reference).items()
            ),
            "Mismatched local records",
        )
        data.append((name, levels))
    for key, name in [
        (STRICT, "SparkQwen strict 0.9.3"),
        (check.TARGET, "Flux Engine 1.3.3"),
    ]:
        peer = peers[key]
        check.ev.check(
            check.lengths(peer) == [r["length"] for r in reference["inputs"]],
            "Different workload",
        )
        levels = {
            k: {"rates": v["rates"], "median": v["rate"], "first_s": v["ttft"]}
            for k, v in peer["concurrency"].items()
        }
        data.append((name, levels))
    for _, groups in data:
        check.ev.check(set(groups) == set(LEVELS), "Missing concurrency")
        for level in groups.values():
            check.ev.check(
                len(level["rates"]) == 3
                and 0 < min(level["rates"]) <= max(level["rates"]) <= 500
                and abs(level["median"] - median(level["rates"])) < 0.001
                and level["first_s"] > 0,
                "Wrong or clipped measurement",
            )
    return data


def graph(data):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="664" viewBox="0 0 1160 664" role="img" aria-labelledby="title desc">',
        '<title id="title">GB10 한 대의 코드 생성 처리량과 첫 토큰</title>',
        '<desc id="desc">각 막대는 동시 요청 수별 세 라운드 중앙값이다. 숫자 아래에 최솟값과 최댓값을 표시했다. 위 세 행은 로컬, 아래 두 행은 외부 서버다. 검증한 Qwen 4 원본 출력과 일치한 로컬 경로는 무손실 BF16이다.</desc>',
        '<rect width="1160" height="664" fill="#fff"/>',
        '<g font-family="Noto Sans CJK KR, Noto Sans KR, sans-serif">',
    ]
    ink = "#132e43"
    gray = "#465e6c"
    green = "#067266"
    blue = "#375a8c"

    def t(x, y, msg, size=16, color=ink, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(msg))}</text>'
        )

    def rect(x, y, w, h, fill):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="2" fill="{fill}"/>'
        )

    t(34, 48, "코드 작성 요청 45개  ·  동시 요청 수에 따른 전체 처리량", 28, ink, True)
    t(
        34,
        80,
        "Qwen4-35B-A3B     /     DGX Spark 1대     /     최대 256토큰     /     세 회차의 중앙값과 최솟값 – 최댓값",
        17,
        gray,
    )
    t(34, 124, "실행 경로", 16, gray, True)
    for j, k in enumerate(LEVELS):
        t(275 + 176 * j, 124, f"{k}개 동시", 16, gray, True)
    t(1124, 124, "8개 첫 토큰", 16, gray, True, "end")
    for name, y, color, bg in [
        ("KREW  ·  GPU 입력부터 CPU로 토큰 반환까지", 140, green, "#e5f5f0"),
        ("공개 서버  ·  HTTP 요청과 응답 스트림 포함", 383, blue, "#e9f0fa"),
    ]:
        rect(24, y, 1112, 34, bg)
        t(35, y + 23, name, 15, color, True)
    for i, (label, groups) in enumerate(data):
        y = (206 + 68 * i) if i < 3 else (449 + 68 * (i - 3))
        color = green if i < 3 else blue
        t(34, y + 7, label, 17, ink, True)
        for j, k in enumerate(LEVELS):
            x = 275 + 176 * j
            levels = groups[k]
            mid = levels["median"]
            rates = levels["rates"]
            t(x, y, f"{mid:.2f}", 20, color, True)
            rect(x, y + 7, 134, 4, "#e7ecee")
            rect(x, y + 7, 134 * mid / 500, 4, color)
            t(x, y + 30, f"{min(rates):.1f} – {max(rates):.1f}", 14, gray)
        t(1124, y + 7, f"{groups['8']['first_s']:.3f}초", 18, color, True, "end")
    rect(24, 575, 1112, 1, "#c5d2dc")
    t(
        34,
        607,
        "막대는 모두 0–500토큰/초 기준이다. 첫 토큰 시간은 동시 요청 8개로 실행한 24건의 중앙값이다.",
        16,
        gray,
    )
    t(
        34,
        637,
        "서버와 로컬은 측정 구간과 가중치가 다르다. 같은 입력 길이가 같은 출력이나 정답률을 뜻하지 않는다.",
        16,
        ink,
        True,
    )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=check.OUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = graph(records(a.folder))
    path = a.folder / "code.svg"
    if a.write:
        path.write_text(result)
    check.ev.check(path.read_text() == result, "Stale code comparison")
    print("Verified three local and two external configurations")
