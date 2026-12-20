"""How often does quantization change the winner at a given BF16 score gap?"""

import argparse
import json
from html import escape
from pathlib import Path
from random import Random

import basalt_local_check as local
import evidence as ev

LABELS = {
    "channel4": "Channel4",
    "packed3": "Table 3.5",
    "ring-mid": "Ring W3",
    "packed2": "Table 2.5",
}
BANDS = local.BANDS
HEADS = ("Tie", "0 < gap ≤ 1", "1 < gap ≤ 4", "Gap > 4")
KEYS = (*BANDS, *(k + "_changed" for k in BANDS), "n", "top1", "candidate_in_base_ties")


def rates(t):
    n = t["n"]
    flips = n - t["top1"]
    tie_flips = t["candidate_in_base_ties"] - t["top1"]
    ev.check(
        n > 0
        and 0 <= tie_flips <= t["tie_changed"] <= flips <= n
        and all(0 <= t[k + "_changed"] <= t[k] for k in BANDS)
        and sum(t[k] for k in BANDS) == n
        and sum(t[k + "_changed"] for k in BANDS) == flips,
        "Bad conditional counts",
    )

    def ratio(a, b):
        return a / b if b else None

    return {k: ratio(t[k + "_changed"], t[k]) for k in BANDS} | {
        "all": flips / n,
        "outside_best": (flips - tie_flips) / n,
        "small_of_changes": ratio(t["tie_changed"] + t["narrow_changed"], flips),
        "wide_of_changes": ratio(t["wide_changed"], flips),
    }


def counts(records):
    return dict(zip(KEYS, map(sum, zip(*records, strict=True)), strict=True))


def analyze(panels, draws):
    """Bootstrap whole conversations, preserving all aligned positions and models."""
    ev.check(set(panels) == set(LABELS) and draws > 0, "Missing weights or draws")
    base = panels["channel4"]
    n = len(base)
    ev.check(
        n > 0 and all(len(p) == n for p in panels.values()), "Unpaired comparisons"
    )
    for p in panels.values():
        for a, b in zip(base, p, strict=True):
            rates(b)
            ev.check(all(a[k] == b[k] for k in BANDS), "Reference gaps changed")
    compact = {k: [tuple(row[s] for s in KEYS) for row in p] for k, p in panels.items()}
    totals = {k: counts(group) for k, group in compact.items()}
    fields = {k: rates(t) for k, t in totals.items()}
    sims = {k: {f: [] for f in row} for k, row in fields.items()}
    rng = Random(824)
    for _ in range(draws):
        idx = rng.choices(range(n), k=n)
        for k, p in compact.items():
            for f, val in rates(counts([p[i] for i in idx])).items():
                if val is not None:
                    sims[k][f].append(val)
    result = {"conversations": n, "draws": draws, "models": {}}
    for k, data in fields.items():
        row = {
            "counts": totals[k],
            "rates": data,
            "interval": {
                f: local.prior.quantiles(v) if len(v) == draws else None
                for f, v in sims[k].items()
            },
        }
        result["models"][k] = row
    return result


def collect(folder, inputs, git):
    panels = {k: [] for k in local.PROFILES[1:]}
    for fold in local.FOLDS:
        base = ev.read(local.filename(folder, local.BASE, fold))
        local.audit(base, inputs, local.BASE, fold, git, None)
        for k, rows in panels.items():
            d = ev.read(local.filename(folder, k, fold))
            rows.extend(local.audit(d, inputs, k, fold, git, base))
    result = analyze(panels, local.prior.SAMPLES)
    saved = ev.read(folder / "summary.json")
    ev.check(
        result["conversations"] == 410 and saved["draws"] == result["draws"],
        "Wrong sample",
    )
    for k, data in result["models"].items():
        ev.check(
            data["counts"]["n"] == 201448
            and all(
                saved["models"][k]["sum"][field] == v
                for field, v in data["counts"].items()
            ),
            "Totals changed",
        )
    return result


def chart(study):
    ink, gray, green, blue, red = "#152C42", "#455E73", "#067967", "#345C90", "#AB4D1D"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="745" viewBox="0 0 1180 745" role="img" aria-labelledby="title desc">',
        '<title id="title">How often did quantization change the first choice?</title>',
        '<desc id="desc">Fractions of answer positions where the top token changed, conditional on the difference between the two largest BF16 logits. Intervals resample whole conversations. The reference is the local BF16 model.</desc>',
        '<rect width="1180" height="745" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def label(x, y, value, size=17, color=ink, bold=False, anchor="start"):
        weight = 700 if bold else 400
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def rect(x, y, w, h, color):
        out.append(
            f'<rect x="{x:.3f}" y="{y:.2f}" width="{w:.3f}" height="{h}" fill="{color}"/>'
        )

    label(
        38,
        39,
        "QWEN4-35B-A3B    /    DGX SPARK    /    BASALT QUALITY V2",
        14,
        green,
        True,
    )
    label(36, 85, "When did the top token change?", 34, ink, True)
    label(
        38,
        119,
        "The gap is the difference between the two highest BF16 scores at the same prefix.",
        18,
        gray,
    )
    counts = study["models"]["channel4"]["counts"]
    label(38, 189, "Weights", 16, gray, True)
    for col, (band, title) in enumerate(zip(BANDS, HEADS, strict=True)):
        x = 199 + col * 200
        label(x + 79, 179, title, 17, ink, True, "middle")
        label(x + 79, 203, f"{counts[band]:,} positions", 15, gray, False, "middle")
    label(1134, 179, "Overall", 17, ink, True, "end")
    label(1134, 203, f"{counts['n']:,} total", 15, gray, False, "end")
    rect(36, 220, 1104, 1, "#CDDBE4")
    for i, (name, title) in enumerate(LABELS.items()):
        y = 266 + i * 91
        model = study["models"][name]
        values = model["rates"]
        if i % 2 == 0:
            rect(26, y - 39, 1128, 88, "#F1F6F8")
        label(39, y + 7, title, 19, ink, True)
        for j, k in enumerate(BANDS):
            x = 199 + j * 200
            color = (blue, blue, green, red)[j]
            v = values[k]
            rng = model["interval"][k]
            label(x, y - 5, "—" if v is None else f"{v:.2%}", 19, color, True)
            rect(x, y + 8, 158, 10, "#D8E2E9")
            if v is not None:
                rect(x, y + 8, 158 * v, 10, color)
            if rng is not None:
                rect(x + 158 * rng[0], y + 12, 158 * (rng[1] - rng[0]), 2, ink)
                for tick in rng:
                    rect(x + 158 * tick, y + 4, 1.5, 18, ink)
        label(1134, y + 6, f"{values['all']:.2%}", 22, ink, True, "end")
    rect(36, 602, 1104, 1, "#CDDBE4")
    label(
        38,
        636,
        "Each bar spans 0–100%. Black marks show 95% intervals from 2,048 resamples of 410 conversations.",
        16,
        gray,
    )
    label(
        38,
        668,
        "Both models select the lowest token ID in a tie. A changed ID can still be one of the original joint winners.",
        16,
        gray,
    )
    label(
        38,
        707,
        "These are next-token disagreements under a fixed history. They do not measure answer accuracy.",
        17,
        ink,
        True,
    )
    out.extend(("</g>", "</svg>", ""))
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=local.FOLDER)
    p.add_argument("--inputs", type=Path, default=local.FOLDER.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = collect(a.folder, a.inputs, a.git)
    svg = chart(result)
    out = a.folder / "margins.json"
    picture = a.folder / "margins.svg"
    if a.write:
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        picture.write_text(svg, encoding="utf-8")
    ev.check(
        ev.read(out) == result and picture.read_text(encoding="utf-8") == svg,
        "Changed gap summary",
    )
    for k in LABELS:
        print(k, result["models"][k]["rates"])


if __name__ == "__main__":
    main()
