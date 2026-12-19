"""Build two same-scale panels for ranked contexts or prompt lookup."""

import argparse
import csv
import math
from pathlib import Path

import evidence as ev
import ranked_inputs as prompts
from ranked_suffix_check import OUT


def read(folder):
    order = [(c, t) for c in prompts.LENGTH for t in prompts.rows(c)]
    modes = ["reference", "mtp", "mixer"]
    with (folder / "summary.csv").open(newline="") as src:
        rows = list(csv.DictReader(src))
    ev.check(
        [(int(r["capacity"]), r["task"], r["method"]) for r in rows]
        == [(c, t, m) for c, t in order for m in modes],
        "Unexpected task or method order",
    )
    result = {}
    for (cap, task), i in zip(order, range(0, len(rows), 3), strict=True):
        triple = rows[i : i + 3]
        ev.check(
            all(
                int(r["prompt"]) == prompts.LENGTH[cap]
                and 1 < int(r["output"]) <= prompts.MAXIMUM[task]
                and r["output"] == triple[0]["output"]
                for r in triple
            ),
            "Unexpected token counts",
        )
        pair = [[float(r[k]) for r in triple] for k in ("decode_median", "wall_tok_s")]
        ev.check(
            all(math.isfinite(x) and x > 0 for rates in pair for x in rates),
            "Invalid rate",
        )
        result[cap, task] = (int(triple[0]["output"]), pair)
    return result


def draw(data):
    ordered = sorted(data, key=lambda item: (item[1] != "table", item[0]))
    rows = [
        (
            "Table" if key[1] == "table" else "Explanation",
            prompts.LENGTH[key[0]],
            *data[key],
        )
        for key in ordered
    ]
    return panels(
        rows,
        "MTP7 + long proposals",
        "MTP with long proposals",
        "The table repeats fixed fields and increments a row number. Explanations use the same topic.",
    )


def lookup(folder):
    tasks = {
        "letter": "Letter",
        "korean": "Korean notice",
        "python": "Python",
        "csv": "CSV",
        "rewrite": "Rewrite",
        "free": "Free response",
    }
    with (folder / "summary.csv").open(newline="") as src:
        rows = list(csv.DictReader(src))
    ev.check(
        [(r["task"], r["method"]) for r in rows]
        == [
            (key, arm)
            for key in tasks
            for arm in ("reference", "mtp", "answer", "lookup")
        ],
        "Missing prompt lookup comparison",
    )
    data = []
    for j, title in enumerate(tasks.values()):
        ref, mtp, answer, reuse = rows[4 * j : 4 * j + 4]
        ev.check(
            all(
                r["input"] == ref["input"] and r["output"] == ref["output"]
                for r in (mtp, answer, reuse)
            )
            and (
                (reuse["strict_edit"] == "True")
                if j < 4
                else reuse["prompt_blocks"] == "0"
            ),
            "Changed length, edit or control policy",
        )
        rates = [
            [float(r[metric]) for r in (ref, mtp, reuse)]
            for metric in ("decode_tok_s", "wall_tok_s")
        ]
        ev.check(
            all(math.isfinite(n) and n > 0 for col in rates for n in col),
            "Invalid rate",
        )
        data.append((title, int(ref["input"]), int(ref["output"]), rates))
    return panels(
        data,
        "MTP7 + prompt lookup",
        "MTP with prompt lookup",
        "All four single edits matched the requested text exactly. The last two tasks reused no prompt spans.",
    )


def panels(data, legend, description, note):
    # The wall rate and the decode rate share both a zero and a scale.
    ceiling = 100 * math.ceil(
        max(n for _, _, _, cols in data for col in cols for n in col) / 100
    )
    colors = ("#56667b", "#325dab", "#007467")
    anchors = (220, 706)
    width = 348
    bottom = 191 + len(data) * 83
    h = bottom + 76
    doc = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="{h}" viewBox="0 0 1160 {h}" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen4-35B-A3B on NVIDIA GB10, tokens per second</title>',
        f'<desc id="desc">One request at a time. Longer bars indicate more tokens per second. Each row compares the original model, MTP7 and {description}. The left panel excludes the wait for the first token. The right panel includes it.</desc>',
        f'<rect width="1160" height="{h}" fill="#ffffff"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#172941" style="font-variant-numeric:tabular-nums">',
    ]

    def label(x, y, value, size=16, weight=400, anchor="start", color="#172941"):
        doc.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{value}</text>'
        )

    label(30, 42, "Qwen4-35B-A3B   /   GB10", 27, 700)
    label(1130, 41, "1 request   ·   greedy   ·   tokens/s", 18, 400, "end")
    for i, (x, title) in enumerate(
        zip(
            (31, 284, 470),
            ("BF16 reference", "MTP7", legend),
            strict=True,
        )
    ):
        doc.append(f'<rect x="{x}" y="69" width="24" height="12" fill="{colors[i]}"/>')
        label(x + 35, 81, title, 17, 600)
    label(30, 126, "Task", 19, 700)
    label(30, 151, "Input → output", 15, 400, color="#455769")
    for x, title in zip(anchors, ("Decode", "Including first token"), strict=True):
        label(x, 126, title, 19, 700)
        for step in range(5):
            px = x + step * width // 4
            label(px, 154, f"{ceiling * step / 4:g}", 14, 400, "middle", "#455769")
            doc.append(
                f'<path d="M{px} 163V{bottom - 18}" stroke="#d1dae2" stroke-width="1"/>'
            )
    for j, (task, length, n, pair) in enumerate(data):
        y = 177 + j * 83
        label(30, y + 21, task, 19, 700)
        label(30, y + 45, f"{length:,} → {n}", 16)
        for x, rates in zip(anchors, pair, strict=True):
            for i, num in enumerate(rates):
                w = num * width / ceiling
                py = y + i * 20
                doc.append(
                    f'<rect x="{x}" y="{py}" width="{w:.3f}" height="13" fill="{colors[i]}"/>'
                )
                label(
                    round(x + w + 9, 2),
                    py + 12,
                    f"{num:.2f}",
                    15,
                    700 if i == 2 else 400,
                )
        if j + 1 < len(data):
            stroke = "#8798ab" if data[j + 1][0] != task else "#e5eaf0"
            doc.append(f'<path d="M30 {y + 68}H1130" stroke="{stroke}"/>')
    label(
        30,
        bottom + 9,
        note,
        17,
    )
    label(
        30,
        bottom + 39,
        "Timed after setup. One reference run per task, two per accelerated method. Both match the original outputs.",
        16,
        400,
        color="#455769",
    )
    return "\n".join([*doc, "</g>", "</svg>", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--write", action="store_true")
    p.add_argument("--lookup", action="store_true")
    a = p.parse_args()
    a.folder = a.folder or (OUT.parent / "lookup" if a.lookup else OUT)
    path = a.folder / "rates.svg"
    expected = (lookup(a.folder) if a.lookup else draw(read(a.folder))).encode()
    if a.write:
        path.write_bytes(expected)
    ev.check(path.read_bytes() == expected, "Stale ranked suffix chart")
    print(
        "Verified both rates for",
        "prompt lookup" if a.lookup else "ranked suffix tasks",
    )


if __name__ == "__main__":
    main()
