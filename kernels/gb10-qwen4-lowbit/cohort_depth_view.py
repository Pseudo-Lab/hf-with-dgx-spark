"""Render the measured HTTP cost of verifying a 16- or 32-row block."""

import argparse
from pathlib import Path

import cohort_check as run
import cohort_view as view
import evidence as ev

START = "<!-- start MTP depth -->"
END = "<!-- end MTP depth -->"


def records(args):
    for profile in run.PROFILES:
        release, anchor = run.anchors(args, profile)
        saved = ev.read(args.folder / f"{profile}-summary.json")
        for cell in run.base.members("many"):
            n = cell[0]
            d = ev.read(args.folder / run.filename(profile, n))
            s = run.audit(d, args, profile, cell, release, anchor, deep=True)
            ev.check(s == saved[str(n)], "Stale MTP depth comparison")
            rows = [s["shallow"]["mtp"], s["deep"]["mtp"]]
            pauses = []
            for mode, data in zip(("mtp", "deep"), rows, strict=True):
                p95, worst = view.pauses(d["passes"], mode)
                ev.check(
                    data["full_length"] and data["worst_gap_ms"] == worst,
                    "Unexpected response length or pause",
                )
                pauses.append(p95)
            yield "W3" if profile == run.base.W3 else "BF16", n, s, pauses


def table(items):
    table = [
        START,
        "| 가중치 | 요청 | 초안 길이 | 초안 없이 | 초안 사용 | 처리량 변화 | 개선 쌍 | 요청당 생성 | 첫 텍스트 ms | 간격 p95 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    steps = [
        "| 가중치 | 요청 | 검증 횟수 | 사용 슬롯 | 비어 있는 슬롯 | 슬롯당 확정 토큰 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, n, s, pauses in items:
        a, b = [s[k]["mtp"]["median"] for k in ("shallow", "deep")]
        x, y = [s["steps"][k] for k in ("shallow", "deep")]
        pairs = s["paired"]["aggregate_tps"]
        ev.check(len(pairs) == 6, "Expected three measured arrivals in two rounds")
        wins = sum(v > 1 for v in pairs)
        ratio = s["ratios"]["aggregate_tps"] - 1
        table.append(
            f"| {label} | {n} | {run.DEPTH[n]} → {run.DEEP[n]} |"
            f" {s['greedy']['median']['aggregate_tps']:.2f} |"
            f" {a['aggregate_tps']:.2f} → {b['aggregate_tps']:.2f} |"
            f" {ratio:+.2%} | {wins}/6 |"
            f" {a['decode_tps']:.2f} → {b['decode_tps']:.2f} |"
            f" {a['ttft_ms']:.0f} → {b['ttft_ms']:.0f} |"
            f" {pauses[0]:.1f} → {pauses[1]:.1f} |"
        )
        steps.append(
            f"| {label} | {n} | {x['replays']} → {y['replays']} |"
            f" {x['active']} → {y['active']} |"
            f" {x['inactive']} → {y['inactive']} |"
            f" {x['useful_per_slot']:.2f} → {y['useful_per_slot']:.2f} |"
        )
    return "\n".join([*table, "", *steps, END])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=run.LARGE)
    p.add_argument("--report", type=Path, default=run.OUT.parents[1] / "localai.md")
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    run.options(p)
    args = p.parse_args()
    before = args.report.read_text()
    ev.check(
        before.count(START) == before.count(END) == 1
        and before.index(START) < before.index(END),
        "Missing or duplicate MTP depth table",
    )
    rendered = table(records(args))
    after = before.split(START)[0] + rendered + before.split(END)[1]
    if args.write:
        args.report.write_text(after)
    ev.check(args.report.read_text() == after, "Stale HTTP depth table")
    print("four depth comparisons and text intervals")


if __name__ == "__main__":
    main()
