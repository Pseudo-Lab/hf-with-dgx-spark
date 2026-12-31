"""Paired 2×2 analysis on all 450 prompts. No GPU or additional scoring."""

import argparse
import json
from collections import Counter
from pathlib import Path

import answer_effects
import answer_time
import evidence as ev
import holdout
import lane_quality_check as scalar
import pair_model_check as pair
import paired

NAMES = ("scalar25", "scalar35", "pair25", "pair35")
# The four simple effects and their common difference of differences.
WEIGHTS = {
    "scalar_width": (-1, 1, 0, 0),
    "pair_width": (0, 0, -1, 1),
    "pair_at_25": (-1, 0, 1, 0),
    "pair_at_35": (0, -1, 0, 1),
    "interaction": (1, -1, -1, 1),
}


def load(root, git):
    panels = {}
    for bits in (2, 3):
        for mod, name, filename in (
            (scalar, "scalar", "lane-quality/panel"),
            (pair, "pair", "pair-model/model"),
        ):
            d = ev.read(root / f"{filename}{bits}.json")
            stats = mod.audit(d, mod.references(root, git, bits), git, bits)
            ev.check(
                stats == ev.read(root / filename.split("/")[0] / f"summary{bits}.json"),
                "Stale inputs",
            )
            panels[name + str(bits) + "5"] = [
                x["result"] for x in d["passes"][0]["answers"]
            ]
    return panels


def convert(values):
    return {
        k: sum(a * b for a, b in zip(values, w, strict=True))
        for k, w in WEIGHTS.items()
    }


def grouped(panels, counts):
    ev.check(panels.keys() == set(NAMES), "Missing or extra arm")
    source = panels[NAMES[0]]
    keys = None
    buckets = []
    for key in NAMES:
        labels = panels[key]
        for a, b in zip(source, labels, strict=True):
            ev.check(
                all(a[k] == b[k] for k in ("task", "subject", "row", "ids_sha256"))
                and type(b["correct"]) is bool,
                "Unpaired prediction",
            )
        order, grades = answer_time.cluster(labels, [0] * len(labels))
        ev.check(
            Counter(subject for subject, _ in order) == counts, "Unexpected strata"
        )
        if keys is None:
            keys = order
        ev.check(order == keys, "Different problem IDs")
        buckets.append([correct for correct, _ in grades])
    return list(zip(*buckets, strict=True))


def bounds(rows, sizes, n, repeats):
    totals = convert(tuple(map(sum, zip(*rows, strict=True))))
    samples = {k: [] for k in WEIGHTS}
    radius = []
    for sample in paired.draws(sizes, repeats, paired.SEED):
        resampled = convert(
            tuple(map(sum, zip(*(rows[i] for i in sample), strict=True)))
        )
        radius.append(max(abs(resampled[k] - totals[k]) for k in WEIGHTS))
        for k, v in resampled.items():
            samples[k].append(100 * v / n)
    # Conservative empirical 95th quantile, in units of one correct answer.
    margin = sorted(radius)[(95 * repeats + 99) // 100 - 1]
    return {
        k: {
            "answers": v,
            "delta_pp": 100 * v / n,
            "interval_pp": paired.interval(samples[k]),
            "simultaneous_pp": [100 * (v - margin) / n, 100 * (v + margin) / n],
        }
        for k, v in totals.items()
    }


def audit(panels):
    counts = {"": 100, **holdout.COUNTS}
    rows = grouped(panels, counts)
    ev.check(len(rows) == 350 and len(panels[NAMES[0]]) == 450, "Changed questionnaire")
    estimates = bounds(rows, [counts[k] for k in sorted(counts)], 450, paired.REPEATS)
    for key, w in WEIGHTS.items():
        saved = estimates[key]
        changes = {}
        for task in holdout.LIMITS:
            subsets = [[r for r in panels[name] if r["task"] == task] for name in NAMES]
            sizes = [sum(r["correct"] for r in sub) for sub in subsets]
            current = changes[task] = {"answers": convert(sizes)[key]}
            if key != "interaction":
                stats = answer_effects.compare(
                    subsets[w.index(-1)], subsets[w.index(1)]
                )
                ev.check(
                    stats["gained"] - stats["lost"] == current["answers"], "Wrong sign"
                )
                current.update({k: stats[k] for k in ("gained", "lost", "same_output")})
        ev.check(
            sum(x["answers"] for x in changes.values()) == saved["answers"],
            "Unmatched task totals",
        )
        saved["tasks"] = changes
        if key != "interaction":
            for k in ("gained", "lost", "same_output"):
                saved[k] = sum(x[k] for x in changes.values())
    return {
        "seed": paired.SEED,
        "draws": paired.REPEATS,
        "counts": counts,
        "scores": {k: sum(r["correct"] for r in panels[k]) for k in NAMES},
        "digests": {k: ev.fingerprint(panels[k]) for k in NAMES},
        "effects": estimates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=pair.OUT.parent)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--git", action="store_true")
    args = parser.parse_args()
    result = audit(load(args.inputs, args.git))
    output = args.inputs / "pair-model/contrasts.json"
    if args.write:
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(result == ev.read(output), "Outdated 2x2 comparison")
    print(
        result["scores"],
        {k: x["simultaneous_pp"] for k, x in result["effects"].items()},
    )


if __name__ == "__main__":
    main()
