"""Contrast prompt extension lengths and keep rejected work visible."""

import argparse
import json
from html import escape
from pathlib import Path

import evidence as ev
import lookup_check as check

GROUPS = (
    ("Earlier single edits", ("letter", "korean", "python", "csv")),
    ("Additional single edits", ("ferry", "library", "yaml")),
    ("Repeated substitutions", ("ledger", "rename")),
    ("Other requests", ("rewrite", "free", "digest")),
)
LABELS = {
    "letter": "English letter",
    "korean": "Korean notice",
    "python": "Python",
    "csv": "CSV",
    "ferry": "Chinese notice",
    "library": "Korean email",
    "yaml": "YAML",
    "ledger": "Ledger",
    "rename": "JavaScript",
    "rewrite": "Rewrite",
    "free": "Explanation",
    "digest": "Summary",
}
METHODS = ("reference", "answer", "lookup", "wide")


def rate(rows):
    first = sum(r["first_ns"] for r in rows)
    elapsed = sum(r["last_ns"] for r in rows) - first
    elapsed_wall = sum(r["total_ns"] for r in rows)
    count = sum(r["tokens"] for r in rows)
    ev.check(0 < elapsed < elapsed_wall and count > len(rows), "Bad group duration")
    return {
        "decode": (count - len(rows)) * 1e9 / elapsed,
        "wall": count * 1e9 / elapsed_wall,
    }


def totals(runs, rows, keys, method):
    series = [r["samples"] for r in runs if r["method"] == method]
    ev.check(len(series) == (1 if method == "reference" else 4), "Repeat count")
    first = [rows[k][method] for k in keys]
    totals = {
        k: sum(item[k] for item in first)
        for k in (
            "blocks",
            "mtp_steps",
            "prompt_accepts",
            "prompt_blocks",
            "prompt_checks",
            "rejected_blocks",
            "output",
        )
    }
    return {
        **totals,
        **rate([s[k] for s in series for k in keys]),
        "replicates": [rate([s[k] for k in keys]) for s in series],
    }


def summary(ref, fast):
    proofs = ref["proof"]["reference"]
    ev.check(set(proofs) == set(LABELS), "Unknown request set")
    rows = {
        k: {m: check.stats(m, k, ref if m == "reference" else fast, p) for m in METHODS}
        for k, p in proofs.items()
    }
    first, new, multi, other = (list(names) for _, names in GROUPS)
    edits = first + new + multi
    groups = {
        "old": first,
        "new": new + multi,
        "single": first + new,
        "repeated": multi,
        "edits": edits,
        "controls": other,
        "all": edits + other,
    }
    arms = {}
    for name, keys in groups.items():
        arms[name] = {
            m: totals(ref["runs"] if m == "reference" else fast["runs"], rows, keys, m)
            for m in METHODS
        }
    strict = sum(rows[k]["wide"]["strict_edit"] for k in edits)
    return {
        "tasks": rows,
        "sets": arms,
        "strict_edits": strict,
        "expected_edits": len(edits),
    }


def chart(info):
    rows = info["tasks"]
    ink = "#172942"
    dull = "#485d72"
    teal = "#007564"
    purple = "#6547af"
    width, height = 1200, 904
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen4 prompt lookup, standard and wide proposals</title>',
        '<desc id="desc">Median single-request decode rate in tokens per second for an answer-only control, a six-token prompt match and a four-token match. The right column shows how many prompt proposals the target accepted in wide mode.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<g font-family="DejaVu Sans, sans-serif" fill="{ink}" style="font-variant-numeric:tabular-nums">',
    ]

    def label(x, y, s, size=15, c=ink, bold=False, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, color):
        out.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>'
        )

    label(30, 43, "How far should Qwen4 copy from the prompt?", 27, ink, True)
    label(1170, 42, "GB10   /   Qwen4-35B-A3B", 16, dull, False, "end")
    label(
        30,
        77,
        "Decode after the first token   ·   median of 4 runs   ·   tokens/s",
        17,
        dull,
    )
    for x, c, title in (
        (32, dull, "Answer only"),
        (214, purple, "Standard lookup"),
        (436, teal, "Wide lookup"),
    ):
        rect(x, 100, 17, 12, c)
        label(x + 26, 112, title, 16, c, True)
    label(1170, 84, "Wide prompt proposals", 16, ink, True, "end")
    label(1170, 111, "accepted / checked", 15, dull, False, "end")
    peak = max(x[m]["decode_tok_s"] for x in rows.values() for m in METHODS[1:])
    ceiling = 100 * (int(peak / 100) + 1)
    left = 192
    for tick in range(0, ceiling + 1, 100):
        x = round(left + tick * 454 / ceiling, 2)
        label(x, 143, tick, 13, dull, False, "middle")
        rect(x, 152, 1, 670, "#dfE5ec")
    for x, c, title in (
        (732, dull, "Answer"),
        (834, purple, "Standard"),
        (927, teal, "Wide"),
    ):
        label(x, 143, title, 14, c, True, "end")
    y = 155
    for heading, group in GROUPS:
        rect(20, y, 1160, 32, "#eef3f7")
        label(30, y + 22, heading, 16, ink, True)
        y += 32
        for key in group:
            item = rows[key]
            label(31, y + 28, LABELS[key], 15)
            for j, (m, c, x) in enumerate(
                (("answer", dull, 732), ("lookup", purple, 834), ("wide", teal, 927))
            ):
                v = item[m]["decode_tok_s"]
                rect(left, y + 7 + j * 10, v * 454 / ceiling, 7, c)
                label(x, y + 28, f"{v:.1f}", 16, c, True, "end")
            prop = item["wide"]
            seen = prop["prompt_checks"]
            good = prop["prompt_accepts"]
            if seen:
                rect(956, y + 17, 84, 12, "#f6ceb9")
                rect(956, y + 17, 84 * good / seen, 12, teal)
            label(
                1167,
                y + 28,
                f"{good} / {seen}" if seen else "none",
                16,
                ink if seen else dull,
                False,
                "end",
            )
            y += 45
    rect(20, y + 2, 1160, 1, "#bfced8")
    label(
        30,
        y + 31,
        "Standard starts after 6 matching tokens. Wide can propose 127 tokens after a match of 4.",
        15,
        dull,
    )
    label(
        30,
        y + 56,
        "The target verifies every accepted token. Peach marks rejected prompt proposals.",
        15,
        dull,
    )
    ev.check(y + 56 < height, "Truncated plot")
    return "\n".join([*out, "</g>", "</svg>", ""]).encode()


def report(folder, write):
    data = summary(ev.read(folder / "reference.json"), ev.read(folder / "mixer.json"))
    for name, raw in (
        (
            "groups.json",
            (
                json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
            ).encode(),
        ),
        ("compare.svg", chart(data)),
    ):
        dest = folder / name
        if write:
            dest.write_bytes(raw)
        ev.check(dest.read_bytes() == raw, "Stale output " + name)
    print("Verified groups and chart for", len(data["tasks"]), "requests")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", nargs="?", type=Path, default=check.OUT.with_name("lookup-127")
    )
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    report(args.folder, args.write)
