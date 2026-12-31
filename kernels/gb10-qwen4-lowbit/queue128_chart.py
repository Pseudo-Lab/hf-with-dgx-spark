"""Compare user-visible intervals and aggregate throughput on the same W3 inputs."""

import argparse
import statistics
from pathlib import Path
from xml.sax.saxutils import escape

import evidence as ev
import queue32_check as small
import queue128_check as large

INK = "#122942"
MUTED = "#4a617a"
BASE = "#536f90"
TUNED = "#007263"


def metrics(data, slots):
    rows = []
    for tag, ink in (("base", BASE), ("routes", TUNED)):
        gaps, waits, arrivals = [], [], []
        total = elapsed = 0
        for trial in data["runs"]:
            if trial["layout"] != tag:
                continue
            for sample in trial["waves"]:
                records = sample["events"]
                assignments = [0] * slots + sorted(item["last_ns"] for item in records)[
                    : len(records) - slots
                ]
                elapsed += sample["ns"]
                for record, start in zip(records, assignments, strict=True):
                    first, end, n = (
                        record[k] for k in ("first_ns", "last_ns", "tokens")
                    )
                    ev.check(
                        0 <= start < first < end <= sample["ns"] and n == 512,
                        "Unexpected W3 request",
                    )
                    gaps.append((n - 1) * 1e9 / (end - first))
                    waits.append((first - start) / 1e9)
                    arrivals.append(first / 1e9)
                    total += n
        ev.check(total == 131072 and len(gaps) == 256, "Incomplete comparison")
        rows.append(
            (
                f"{slots}  /  " + ("base" if tag == "base" else "tuned"),
                ink,
                (
                    total * 1e9 / elapsed,
                    statistics.median(gaps),
                    statistics.median(waits),
                    statistics.median(arrivals),
                ),
            )
        )
    return rows


def chart(rows):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 590" width="1000" height="590" role="img" aria-labelledby="title description">',
        '<title id="title">Qwen4-35B-A3B W3 on one GB10</title>',
        '<desc id="description">Two 64-request waves with 32 slots versus one wave of 128. Throughput includes prefill. Per-request generation rates exclude the first token. Latency is measured from assignment or from wave start.</desc>',
        '<rect width="1000" height="590" fill="#f5f8fb"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def text(x, y, s, size=15, color=INK, anchor="start", weight=400):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}" fill="{color}">{escape(s)}</text>'
        )

    text(24, 36, "Qwen4-35B-A3B   /   W3 on one GB10", 24, weight=700)
    text(
        24,
        63,
        "32 slots in two waves of 64    •    128 slots in one wave    •    512 tokens per request    •    two trials per layout",
        15,
        MUTED,
    )
    for i, (title, label) in enumerate(
        (
            ("Aggregate throughput", "tokens/s, including prefill"),
            ("Per-request generation", "median tokens/s, excluding first token"),
            (
                "First token after slot assignment",
                "median seconds, excluding queue wait",
            ),
            ("First token from wave start", "median seconds, including queue wait"),
        )
    ):
        left = 18 + 488 * (i % 2)
        top = 82 + 235 * (i // 2)
        out.append(
            f'<rect x="{left}" y="{top}" width="476" height="223" fill="#fff" rx="10"/>'
        )
        text(left + 16, top + 30, title, 18, weight=700)
        text(left + 16, top + 52, label, 14, MUTED)
        maximum = max(vals[i] for _, _, vals in rows)
        for j, (name, ink, values) in enumerate(rows):
            y = top + 82 + 36 * j
            text(left + 16, y + 5, name, 15, ink)
            w = values[i] / maximum * 246
            out.append(
                f'<rect x="{left + 135}" y="{y - 9}" width="{w:.2f}" height="18" rx="3" fill="{ink}"/>'
            )
            text(left + 458, y + 5, format(values[i], ".2f"), 15, INK, "end", 700)
    text(
        24,
        574,
        "Same weights, different scheduling. Each panel starts at zero. Shorter bars are better for the two latency panels.",
        15,
        MUTED,
    )
    out.append("</g></svg>\n")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--small", type=Path, default=small.OUT)
    p.add_argument("--large", type=Path, default=large.OUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    rows = []
    for path, slots in ((a.small, 32), (a.large, 128)):
        d = ev.read(path / "result.json")
        summary = ev.read(path / "summary.json")
        items = metrics(d, slots)
        for name, row in zip(("base", "routes"), items, strict=True):
            ev.check(row[2][0] == summary[name]["tps"], "Inconsistent timing")
        rows.extend(items)
    path = a.large / "slots.svg"
    s = chart(rows)
    if a.write:
        path.write_text(s, encoding="utf-8")
    ev.check(path.read_text(encoding="utf-8") == s, "Stale W3 chart")
    print(rows)


if __name__ == "__main__":
    main()
