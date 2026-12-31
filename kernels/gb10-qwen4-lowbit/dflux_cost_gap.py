"""Compare decisions at shared output positions and split measured decoding time.

Use the first, independently verified pass for agreement at common offsets.
Use both timed passes for time and all tags of one prompt for sensitivity.
"""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import dflux_cost_check as cost
import dflux_gap as gap
import evidence as ev

panel = cost.panel


def starts(code, free, n=panel.N):
    """Map number of committed IDs, including prefill, to (width, hits, available hits)."""
    work = panel.counts("B", code, free, limit=n)
    book = {}
    pos = 1
    for v, p in zip(bytes.fromhex(code), bytes.fromhex(free), strict=True):
        k, m = divmod(v, 16)
        book[pos] = (k, m, p)
        pos += 1 + m
    ev.check(pos + work["tail"] == n, "Missed final token")
    return book


def align(a, b):
    shared = sorted(a.keys() & b.keys())
    ev.check(shared and shared[0] == 1, "Missing initial block")
    same = [i for i in shared if a[i][2] == b[i][2]]
    return {
        "before": len(a),
        "after": len(b),
        "common": len(shared),
        "less_available": sum(a[i][2] > b[i][2] for i in shared),
        "more_available": sum(a[i][2] < b[i][2] for i in shared),
        "equal_available": len(same),
        "shorter_width": sum(a[i][0] > b[i][0] for i in shared),
        "longer_width": sum(a[i][0] < b[i][0] for i in shared),
        "fewer_at_equal": sum(a[i][1] > b[i][1] for i in same),
        "more_at_equal": sum(a[i][1] < b[i][1] for i in same),
        "hits_at_equal_delta": sum(b[i][1] - a[i][1] for i in same),
    }


def analyze(rows, events, external):
    keys = list(cost.KEYS)
    arms = {**{k: rows[k] for k in keys}, "hibana": external}
    ratios = gap.peer.pairs(arms)
    metrics = {k: gap.peer.gap.groups(r)["total"] for k, r in arms.items()}
    links = {}
    for x, y in combinations(keys, 2):
        ev.check(ratios[f"{x}/{y}"]["same_outputs_24"] == 24, "Unmatched outputs")
        by_tag = [align(a, b) for a, b in zip(events[x], events[y], strict=True)]
        ev.check(len(by_tag) == 24, "Need 24 tagged prompts per method")
        total = panel.add(by_tag)
        left, right = metrics[x], metrics[y]
        ev.check(
            total["before"] * 2 == left["rounds"]
            and total["after"] * 2 == right["rounds"],
            "Timing and agreement counts differ",
        )
        links[y + x] = {
            "by_tag": by_tag,
            "total": total,
            "cost": gap.allocation(left, right),
            "swaps": gap.sensitivity(rows[x], rows[y]),
        }
    return {
        "timing": metrics,
        "pairs": ratios,
        "comparison": links,
        "required_ms": {
            k: 1000 * metrics[k]["tokens_per_round"] / metrics["hibana"]["decode"]
            for k in keys
        },
    }


def collect(root, folder, git):
    d = ev.read(folder / "result.json")
    measured = cost.audit(d, root, git)
    stock, _, prior = panel.controls(root, False)
    base = ev.read(root / "dflux-public/result.json")
    history = cost.receipts(d, base)
    rows = {k: [] for k in cost.KEYS}
    events = {k: [starts(c, f) for c, f in zip(*history[k], strict=True)] for k in rows}
    for run in d["runs"]:
        key = run["arm"]
        for t, r, src, f in zip(
            run["timed"], prior["proof"], stock["samples"], history[key][1], strict=True
        ):
            row = panel.trial.sample(t, r, src)
            work = panel.counts("B", t["code"], f)
            row.update(rounds=work["blocks"], matched=work["accepted"])
            rows[key].append(row)
    peer = gap.peer.gap.peer(root / "community/hibana-fast-12.json", stock)
    result = analyze(rows, events, peer)
    for k in rows:
        t = result["timing"][k]
        u = measured["methods"][k]["pooled"]
        ev.check(
            math.isclose(t["all"], u["end_to_end"], rel_tol=1e-12)
            and math.isclose(t["decode"], u["decode"], rel_tol=1e-12),
            "Changed elapsed times",
        )
    return result


def chart(report):
    """Diverging bars share the same seconds scale across all three contrasts."""
    title = "검증 횟수만 줄이면 얼마나 빨라질까"
    descriptions = []
    ink = "#172F45"
    muted = "#485F72"
    save = "#007769"
    cost = "#B64C1D"
    width, height = 1104, 385
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title detail">',
        f'<title id="title">{title}</title>',
        '<rect width="100%" height="100%" rx="16" fill="#F5F8FA"/>',
        '<g font-family="Noto Sans CJK KR, Apple SD Gothic Neo, sans-serif">',
    ]

    def text(x, y, msg, size=17, color=ink, anchor="start", weight=400):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{msg}</text>'
        )

    text(30, 43, title, 27, weight=700)
    text(
        30,
        76,
        "Qwen4 Channel4  ·  공개 요청 24건 × 2회  ·  첫 토큰 이후 24,528개를 생성한 시간의 차이",
        17,
        muted,
    )
    keys = ["BA", "CB", "CA"]
    labels = [
        "A → B   검증 비용률 8% → 4%",
        "B → C   초안 어휘 축소",
        "A → C   두 변경 모두 적용",
    ]
    c = report["comparison"]
    center = 608
    peak = max(abs(c[k]["cost"][p]) for k in keys for p in ("blocks_ms", "step_ms"))
    unit = 211 / max(peak, 1)
    text(300, 114, "← 시간 절약", 16, save)
    text(904, 114, "시간 증가 →", 16, cost, "end")
    text(center, 114, "0초", 16, muted, "middle")
    text(1068, 114, "합계", 16, muted, "end")
    lines.append('<path d="M608 121 V327" stroke="#8195A4" stroke-width="1.5"/>')
    for j, (k, label) in enumerate(zip(keys, labels, strict=True)):
        y = 146 + 70 * j
        text(30, y + 15, label, 17, weight=600)
        costs = c[k]["cost"]
        desc = [label]
        for i, (col, name) in enumerate(
            (("blocks_ms", "횟수"), ("step_ms", "회당 시간"))
        ):
            yy = y + 24 * i
            v = costs[col]
            w = abs(v) * unit
            start = center if v >= 0 else center - w
            color = cost if v >= 0 else save
            lines.append(
                f'<rect x="{start:.2f}" y="{yy - 14}" width="{w:.2f}" height="16" rx="3" fill="{color}"/>'
            )
            value = f"{v / 1000:+.2f}초"
            text(
                round(start + w + 7) if v >= 0 else round(start - 7),
                yy,
                value,
                16,
                color,
                "start" if v >= 0 else "end",
                600,
            )
            desc.append(name + " " + value)
        net = costs["total_ms"]
        text(
            1068,
            y + 17,
            f"{net / 1000:+.2f}초",
            19,
            cost if net >= 0 else save,
            "end",
            700,
        )
        descriptions.append(" ".join(desc) + f" 합계 {net / 1000:+.2f}초")
    text(
        30,
        361,
        "위 막대는 검증 횟수 변화, 아래 막대는 회당 시간 변화에 해당합니다. 다른 인자를 두 설정의 평균으로 고정했습니다.",
        16,
        muted,
    )
    lines.insert(2, '<desc id="detail">' + " / ".join(descriptions) + "</desc>")
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=cost.OUT)
    p.add_argument("--inputs", type=Path, default=panel.ROOT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    d = collect(a.inputs, a.folder, a.git)
    file = a.folder / "gap.json"
    raw = json.dumps(d, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if a.write:
        file.write_text(raw)
    ev.check(raw == file.read_text(), "Stale DFlux comparison")
    svg = a.folder / "time.svg"
    expect = chart(d)
    if a.write:
        svg.write_text(expect)
    ev.check(svg.read_text() == expect, "Stale verification cost chart")
    for key, r in d["comparison"].items():
        print(key, r["total"]["common"], round(r["cost"]["total_ms"], 3))
