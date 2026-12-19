"""Check the 40-layer bit allocation independently by counting W3 matrices."""

import argparse
import json
from functools import cache
from math import comb
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

import budgets
import evidence as ev
import sparkles_check

N = 40
EXPERTS = 256
DIVISOR = N * EXPERTS * 10**12
WIDTHS = ((3, 3), (3, 4), (4, 3), (4, 4))
# Number of parameters in each matrix for one layer, across 256 experts.
ELEMENTS = (256 * 1024 * 2048, 256 * 2048 * 512)
COLUMNS = (256 * 2048, 256 * 512)


def saved(side):
    # P4 stores 16 bytes per 32 weights, including its scale bits. W3
    # additionally stores one FP16 per 128 values, one per input column
    # and one table of 1024 pairs of 16-bit values per matrix.
    size = ELEMENTS[side]
    return size // 8 - size // 64 - COLUMNS[side] * 2 - 4096


def independent(costs, full, cap):
    """Solve suffixes for an exact count of W3 up and down matrices.

    The production planner works forward in bytes. Here all layers start at
    P4, removing the lookup table only when every matrix switches to W3.
    """
    n = len(costs)

    @cache
    def visit(i, up, down):
        if not i:
            return 0, ()
        choices = []
        for j, (a, b) in enumerate(WIDTHS):
            u, d = up - (a == 3), down - (b == 3)
            if 0 <= u < i and 0 <= d < i:
                loss, tail = visit(i - 1, u, d)
                choices.append((loss + costs[n - i][j], (j, *tail)))
        return min(choices)

    candidates = []
    masks = 0
    for up in range(n + 1):
        for down in range(n + 1):
            size = full - up * saved(0) - down * saved(1)
            if not up == down == n:
                size += 512
            loss, layout = visit(n, up, down)
            if size <= cap:
                masks += comb(n, up) * comb(n, down)
                candidates.append((loss, size, layout))
    visit.cache_clear()
    ev.check(bool(candidates), "No feasible assignment")
    return min(candidates), len(candidates), masks


def compare(weights, p4, *, channels):
    sparkles_check.seal(weights)
    sparkles_check.seal(p4)
    full = p4["model_bytes"]
    plans = weights["plans"]
    cap = weights["limit"]
    layers = weights["rows"]
    ev.check(
        cap * 2 == budgets.PARAMETERS
        and len(layers) == N
        and weights["scale"] == 10**12
        and set(plans)
        == ({"blend4", "spread4", "channel4"} if channels else {"blend4", "spread4"}),
        "Unexpected allocation inputs",
    )
    costs = [[sum(x) for x in zip(*r["scores"], strict=True)] for r in layers]

    def certify(key, prices):
        (score, size, path), feasible, masks = independent(prices, full, cap)
        row = plans[key]
        ev.check(
            (row["distortion"], row["resident_bytes"], row["mask"])
            == (score, size, list(path)),
            "Independent optimum differs",
        )
        return feasible, masks

    feasible, masks = certify("blend4", costs)
    if channels:
        direction = [
            [
                layer["channels"][0][j >> 1]["loss"]
                + layer["channels"][1][j & 1]["loss"]
                for j in range(4)
            ]
            for layer in layers
        ]
        ev.check(
            certify("channel4", direction) == (feasible, masks), "Different budget"
        )

    def objective(m):
        return sum(v[i] for i, v in zip(m, costs, strict=True))

    fixed = [0 if i in (4, 12, 20, 28, 36) else 3 for i in range(N)]
    ev.check(plans["spread4"]["mask"] == fixed, "Wrong control")
    rows = []
    for i, c in enumerate(costs):
        row = {"layer": i}
        for code, v in zip(("33", "34", "43", "44"), c, strict=True):
            row["cost_" + code] = v
        for label, p in plans.items():
            row[label + "_up"], row[label + "_down"] = WIDTHS[p["mask"][i]]
        rows.append(row)
    metrics = {}
    for name, p in plans.items():
        path = p["mask"]
        up, down = [sum(WIDTHS[j][side] == 3 for j in path) for side in range(2)]
        used = full - up * saved(0) - down * saved(1) + 512
        ev.check(
            used == p["resident_bytes"] <= cap
            and (name == "channel4" or objective(path) == p["distortion"]),
            "Incorrect bytes or loss",
        )
        metrics[name] = {
            "model_with_tables": used,
            "left_bytes": cap - used,
            "w3_up": up,
            "w3_down": down,
            "proxy": objective(path) / DIVISOR,
        }
    path = plans["blend4"]["mask"]
    rotations = []
    for k in range(N):
        r = path[-k:] + path[:-k]
        member = objective(r)
        ev.check(
            member >= plans["blend4"]["distortion"], "Rotation would improve the plan"
        )
        rotations.append(
            {
                "shift": k,
                "up": "".join(str(WIDTHS[j][0]) for j in r),
                "down": "".join(str(WIDTHS[j][1]) for j in r),
                "loss": member,
                "proxy": member / DIVISOR,
            }
        )
    alternatives = [r["proxy"] for r in rotations[1:]]
    info = {
        "limit": cap,
        "counts": (N + 1) ** 2,
        "feasible_counts": feasible,
        "feasible_layouts": str(masks),
        "all_layouts": str(4**N),
        "saved_w3": list(map(saved, (0, 1))),
        "plans": metrics,
        "all_w3_loss": objective([0] * N) / DIVISOR,
        "all_p4_loss": objective([3] * N) / DIVISOR,
        "shift_min": min(alternatives),
        "shift_median": median(alternatives),
        "shift_max": max(alternatives),
    }
    return info, rows, rotations


def diagram(summary, rows, rotations):
    """Use separate axes for the per-layer choice and whole-checkpoint proxy."""
    colors = {3: ("#075d64", "#ffffff"), 4: ("#e4ecf2", "#314f60")}
    plans = summary["plans"]
    labels = {"blend4": "출력 오차", "spread4": "일정 간격", "channel4": "채널 손실"}
    height = 460 + len(plans) * 88
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 {height}" width="1160" height="{height}" role="img" aria-labelledby="title desc">',
        '<title id="title">40개 층의 W3·P4 선택과 같은 용량에서의 위치 변경</title>',
        '<desc id="desc">각 층의 상향과 하향 투영별 비트 폭을 보여 준다. 아래는 출력 오차 배치만 오른쪽으로 옮긴 경우의 가중치 기반 추정값이다.</desc>',
        '<style>text{font-family:"Noto Sans CJK KR","Malgun Gothic",sans-serif;font-variant-numeric:tabular-nums}</style>',
    ]

    def rect(x, y, w, h, fill, r=0):
        out.append(
            f'<rect x="{x}" y="{y:.2f}" width="{w}" height="{h:.2f}" fill="{fill}" rx="{r}"/>'
        )

    def label(x, y, s, *, size=16, color="#102b3d", anchor="start", bold=False):
        weight = 700 if bold else 400
        out.append(
            f'<text x="{x}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{escape(str(s))}</text>'
        )

    rect(0, 0, 1160, height, "#ffffff")
    label(30, 39, "Qwen 4 전문가 투영 80개의 비트 배분", size=25, bold=True)
    label(
        30,
        70,
        "텍스트 모델 전체 평균 4비트 이하   ·   한 칸은 같은 층의 전문가 256개",
        color="#456476",
    )
    for bit, x in [(3, 773), (4, 949)]:
        bg, fg = colors[bit]
        rect(x, 29, 24, 28, bg, 4)
        label(x + 12, 49, bit, bold=True, color=fg, anchor="middle")
        label(x + 32, 49, {3: "W3 순환 코드", 4: "P4 공유 배율"}[bit])
    start = 188
    label(30, 111, "배치", bold=True)
    label(116, 111, "투영", bold=True)
    for i in range(N):
        label(start + 23 * i + 10, 111, i, size=13, color="#486474", anchor="middle")
    for t, key in enumerate(plans):
        y = 123 + 88 * t
        rect(20, y - 4, 1116, 78, "#f6f8fa", 6)
        label(30, y + 28, labels[key], size=15, bold=True)
        bpw = 8 * plans[key]["model_with_tables"] / budgets.PARAMETERS
        label(30, y + 53, f"{bpw:.5f}비트", size=13, color="#395f71")
        for v, (side, title) in enumerate([("up", "상향"), ("down", "하향")]):
            top = y + 3 + v * 33
            label(116, top + 20, title, size=15)
            for i, row in enumerate(rows):
                bit = row[key + "_" + side]
                bg, fg = colors[bit]
                x = start + 23 * i
                rect(x, top, 21, 29, bg, 3)
                label(
                    x + 10.5,
                    top + 20,
                    bit,
                    color=fg,
                    anchor="middle",
                    size=15,
                    bold=bit == 3,
                )
    top = 127 + 88 * len(plans)
    label(
        30,
        top + 25,
        "출력 오차 기준으로 선택한 배치의 위치만 옮기면",
        size=20,
        bold=True,
    )
    label(
        30,
        top + 54,
        "상향과 하향을 함께 순환 이동한다. 0은 원래 배치다. 세로축은 가중치로 추정한 상대 오차이며 낮을수록 좋다.",
        size=15,
        color="#456476",
    )
    hi = max(r["proxy"] for r in rotations)
    ymax = max(0.03, hi * 1.03)
    span = 151
    floor = top + 246
    for j in range(4):
        y = floor - j * span / 3
        rect(114, y, 990, 1, "#d9e3e9")
        label(98, y + 5, f"{j * ymax / 3:.3f}", size=14, color="#486474", anchor="end")
    for i, r in enumerate(rotations):
        h = r["proxy"] * span / ymax
        x = 120 + i * 24.5
        rect(x, floor - h, 19, h, "#065b65" if i == 0 else "#6c91a6", 2)
        if i % 5 == 0 or i == 39:
            label(x + 9, floor + 22, i, size=14, anchor="middle")
    label(1103, floor + 22, "층", size=14, anchor="end")
    s = plans["blend4"]["proxy"]
    mid = summary["shift_median"]
    label(
        30,
        top + 307,
        f"원래 배치   {s:.6f}     ·     39개 이동 배치의 중앙값   {mid:.6f}     ·     같은 용량의 배치 비교이며 실제 정답률은 별도 측정",
        size=16,
        color="#294a5c",
        bold=True,
    )
    return "\n".join(out + ["</svg>", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--panel", type=Path, default=ev.OUT.parent)
    p.add_argument("--channels", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    base = a.folder or a.panel / ("channel4" if a.channels else "blend4")
    src = ev.read(base / "weights.json")
    p4 = ev.read(a.panel / "microscale/weights.json")
    s, rows, shifts = compare(src, p4, channels=a.channels)
    for name, body in [
        ("allocation.json", json.dumps(s, indent=2, allow_nan=False) + "\n"),
        ("allocation.csv", sparkles_check.table(rows)),
        ("rotations.csv", sparkles_check.table(shifts)),
        ("allocation.svg", diagram(s, rows, shifts)),
    ]:
        dst = base / name
        if a.write:
            dst.write_bytes(body.encode())
        ev.check(dst.read_bytes() == body.encode(), "Stale allocation report " + name)
    print("Verified the optimal projection counts and equal-byte rotations")


if __name__ == "__main__":
    main()
