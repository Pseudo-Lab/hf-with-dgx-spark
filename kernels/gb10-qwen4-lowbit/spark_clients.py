"""Compare the arrival of nonempty text fragments for three GB10 HTTP configurations."""

import argparse
import itertools
import json
from math import ceil
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

import evidence as ev
import spark_fused_check as fused
import spark_http_check as http

SLOT = 8
LABELS = ("Vector", "Fused", "Joined")


def metrics(rows):
    """Timestamps start at the individual client, in recorded admission order."""
    ev.check(len(rows) == http.N, "Missing HTTP client")
    for item in rows:
        t = item["chunks"]
        ev.check(
            16 <= len(t) <= http.LIMIT + 1
            and all(http.positive(x) for x in t)
            and all(a < b for a, b in itertools.pairwise(t))
            and t[-1] <= item["elapsed"],
            "Missing, unordered or late fragment",
        )

    def summarize(group):
        def ms(fn):
            return median(fn(z["chunks"]) for z in group) / 1e6

        return {
            "count": len(group),
            "first": ms(lambda x: x[0]),
            "second": ms(lambda x: x[1]),
            "pause": ms(lambda x: x[1] - x[0]),
            "sixteenth": ms(lambda x: x[15]),
            "over_1s": sum(
                r["chunks"][1] - r["chunks"][0] > 1_000_000_000 for r in group
            ),
        }

    slots = [
        summarize([r for i, r in enumerate(rows) if i % http.WIDTH // SLOT == j])
        for j in range(http.WIDTH // SLOT)
    ]
    ev.check(all(b["count"] == 32 for b in slots), "Unexpected admission group")
    return {"pooled": summarize(rows), "slots": slots}


def compare(source, current):
    ev.check(len(source) == len(current) == http.N, "Mismatched request count")
    ev.check(
        all(
            len(a["chunks"]) == len(b["chunks"])
            for a, b in zip(source, current, strict=True)
        ),
        "Different fragment counts",
    )

    def paired(fn):
        delta = [
            fn(b["chunks"]) - fn(a["chunks"])
            for a, b in zip(source, current, strict=True)
        ]
        return {
            "wins": sum(d < 0 for d in delta),
            "ties": delta.count(0),
            "median_change_ms": median(delta) / 1e6,
        }

    return {
        "first": paired(lambda t: t[0]),
        "second": paired(lambda t: t[1]),
        "pause": paired(lambda t: t[1] - t[0]),
        "sixteenth": paired(lambda t: t[15]),
    }


def collect(args):
    output = {}
    raw = []
    for i, (label, folder) in enumerate(
        zip(LABELS, (args.vector, args.fusion, args.folder), strict=True)
    ):
        a = argparse.Namespace(**(vars(args) | {"fused": i == 1, "joined": i == 2}))
        d = ev.read(folder / "result.json")
        run = http.audit(d, http.inputs(a), a.git)
        ev.check(run == ev.read(folder / "summary.json"), "Stale HTTP timing")
        if raw:
            fused.compare(raw[0], d)
        raw.append(d)
        output[label] = metrics(fused.clients(d))
    output["joined_vs_vector"] = compare(fused.clients(raw[0]), fused.clients(raw[-1]))
    output["joined_vs_fused"] = compare(fused.clients(raw[1]), fused.clients(raw[-1]))
    return output


def chart(data):
    """Make ticks readable on GitHub. Keep all fragment arrival times on one axis."""
    ink, grey, sea, orange = "#122942", "#465e74", "#006F62", "#B54B0B"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="796" viewBox="0 0 1180 796" role="img" aria-labelledby="title desc">',
        '<title id="title">Waiting for the second text fragment on GB10</title>',
        '<desc id="desc">HTTP client measurements by admission slot. Bars show the median times of the first, second and sixteenth nonempty text fragments. The pause column shows the median individual wait between the first two fragments.</desc>',
        '<rect width="1180" height="796" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def label(x, y, value, size=15, color=ink, bold=False, anchor="start"):
        weight = 700 if bold else 400
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def rect(x, y, w, h, color):
        out.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>'
        )

    label(
        38,
        39,
        "QWEN4-35B-A3B    /    W3    /    DGX SPARK    /    32 HTTP CLIENTS",
        14,
        sea,
        True,
    )
    label(36, 82, "How long until the second fragment?", 32, ink, True)
    label(
        38,
        116,
        "Each row pools 32 responses across four cohorts. Time starts when each client sends its request.",
        17,
        grey,
    )
    palette = ("#667F99", "#CF6228", "#008577")
    for (x, text), color in zip(
        ((38, "To first text"), (225, "First to second"), (426, "Second to 16th")),
        palette,
        strict=True,
    ):
        rect(x, 146, 22, 12, color)
        label(x + 31, 158, text, 15, ink)
    label(1140, 158, "Medians in seconds", 15, grey, True, "end")
    groups = [(i, tag, data[tag]["slots"][i]) for i in range(4) for tag in LABELS]
    peak = max(row["sixteenth"] for _, _, row in groups)
    end = ceil(peak / 500) * 500
    x0, x1 = 216, 765

    def loc(ms):
        return x0 + (x1 - x0) * ms / end

    label(38, 201, "Slot", 14, grey, True)
    label(117, 201, "Profile", 14, grey, True)
    for x, t in zip(
        (847, 942, 1040, 1140), ("1st", "Pause", "2nd", "16th"), strict=True
    ):
        label(x, 201, t, 14, orange if t == "Pause" else grey, True, "end")
    for i in range(4):
        y = 215 + i * 119
        if i % 2 == 0:
            rect(25, y, 1131, 115, "#F1F5F8")
        label(38, y + 61, f"{1 + 8 * i}–{8 + 8 * i}", 15, ink, True)
    step = 500 if end <= 4500 else 1000
    for at in range(0, end + 1, step):
        x = loc(at)
        rect(x, 215, 1, 469, "#d8e1e7")
        label(f"{x:.1f}", 201, f"{at / 1000:g}", 14, grey, False, "middle")
    for i, tag, v in groups:
        y = 235 + 119 * i + 36 * LABELS.index(tag)
        label(117, y + 5, tag, 15, ink, tag == LABELS[-1])
        points = [x0] + [loc(v[k]) for k in ("first", "second", "sixteenth")]
        for left, right, color in zip(points[:-1], points[1:], palette, strict=True):
            rect(left, y - 7, right - left, 14, color)
        for x, k in zip(
            (847, 942, 1040, 1140),
            ("first", "pause", "second", "sixteenth"),
            strict=True,
        ):
            label(
                x,
                y + 5,
                f"{v[k] / 1000:.3f}",
                15,
                orange if k == "pause" else ink,
                tag == LABELS[-1],
                "end",
            )
    rect(38, 711, 1102, 1, "#ccd8e1")
    label(
        38,
        742,
        "Bars join median arrival times. Pause is the median of the individual gaps, so subtracting columns can give a different value.",
        14,
        grey,
    )
    label(
        38,
        768,
        "Only nonempty text events count. One event can contain text from more than one token. All runs use the same 128 requests.",
        14,
        grey,
    )
    out.append("</g></svg>\n")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    http.options(p)
    p.add_argument("folder", nargs="?", type=Path, default=http.JOIN)
    p.add_argument("--vector", type=Path, default=http.OUT)
    p.add_argument("--fusion", type=Path, default=http.FUSION)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = collect(args)
    svg = chart(result)
    src = args.folder / "clients.json"
    path = args.folder / "clients.svg"
    if args.write:
        src.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        path.write_text(svg, encoding="utf-8")
    ev.check(
        ev.read(src) == result and path.read_text(encoding="utf-8") == svg,
        "Stale HTTP client data",
    )
    print(result["joined_vs_vector"])


if __name__ == "__main__":
    main()
