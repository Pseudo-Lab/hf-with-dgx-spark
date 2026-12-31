"""Study paired Qwen4 grading changes, bilingual clusters and matched FIFO replays."""

import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path

import answer_time
import blend_paired as diagnostics
import evidence as ev
import expert_model_check as model
import holdout
import paired
import queue_pairs

PAIRS = (
    ("reference", "expert4"),
    ("reference", "expert35"),
    ("channel4", "expert4"),
    ("channel4", "expert35"),
    ("expert4", "expert35"),
)


def sign_test(deltas):
    """Two-sided exact sign-flip test of the total, one flip per question.

    Under the paired exchangeability null, switch methods together on both
    languages. Opposite changes on a translation pair cancel within its unit.
    """
    counts = Counter(abs(d) for d in deltas)
    ev.check(
        set(counts) <= {0, 1, 2} and all(type(x) is int for x in deltas),
        "Invalid paired question counts",
    )
    threshold = abs(sum(deltas))
    a, b = counts[1], counts[2]
    weight = sum(
        comb(a, i) * comb(b, j)
        for i in range(a + 1)
        for j in range(b + 1)
        if abs(2 * i - a + 2 * (2 * j - b)) >= threshold
    )
    return weight / (1 << (a + b))


def clustered(panel, *, repeats=paired.REPEATS):
    sizes = {"": 100, **holdout.COUNTS}
    names = None
    columns = {}
    for key, rows in panel.items():
        keys, vals = answer_time.cluster(rows, [row["length"] for row in rows])
        if names is None:
            names = keys
        ev.check(
            keys == names and Counter(k for k, _ in keys) == sizes and len(rows) == 450,
            "Unmatched bilingual panel",
        )
        columns[key] = vals
    draws = list(paired.draws([sizes[k] for k in sorted(sizes)], repeats, paired.SEED))
    aggregate = {k: paired.aggregates(c, draws) for k, c in columns.items()}
    rows = []
    for a, b in PAIRS:
        x, y = columns[a], columns[b]
        differences = [new[0] - old[0] for old, new in zip(x, y, strict=True)]
        left, right = (tuple(map(sum, zip(*c, strict=True))) for c in (x, y))
        samples = list(zip(aggregate[a], aggregate[b], strict=True))
        gain = [100 * (r[0] - l[0]) / 450 for l, r in samples]
        cost = [ratio for l, r in samples if (ratio := paired.ratios(l, r)) is not None]
        rows.append(
            {
                "baseline": a,
                "candidate": b,
                "correct": [left[0], right[0]],
                "tokens": [left[1], right[1]],
                "cluster_changes": [differences.count(v) for v in range(-2, 3)],
                "delta_pp": sum(differences) * 100 / 450,
                "delta_interval_pp": paired.interval(gain),
                "cost_ratio": paired.ratios(left, right),
                "cost_interval": paired.interval(cost),
                "undefined_cost_draws": repeats - len(cost),
                "p_clustered": sign_test(differences),
            }
        )
    for row, p in zip(rows, paired.holm([x["p_clustered"] for x in rows]), strict=True):
        row["p_holm"] = p
    return rows


def timing(old, new):
    """Absolute timestamps are relative to each KMMLU or math queue start."""
    ev.check(
        queue_pairs.plan(old["runs"]) == queue_pairs.plan(new["runs"]),
        "Changed schedule or generated IDs",
    )
    result = []
    first, second = [], []
    for order, p, q in zip(
        ("forward", "reverse"), old["runs"], new["runs"], strict=True
    ):
        for key in ("kmmlu", "math"):
            x, y = p[key], q[key]
            first.extend(x["items"])
            second.extend(y["items"])
            result.append(
                {
                    "order": order,
                    "queue": key,
                    "before_s": x["total_ns"] / 1e9,
                    "after_s": y["total_ns"] / 1e9,
                    **queue_pairs.interval(x["items"], y["items"]),
                }
            )
    ev.check(len(first) == len(second) == 900, "Expected all request/order pairs")
    return {"trials": result, "overall": queue_pairs.interval(first, second)}


def study(a):
    folder = a.folder
    summary = ev.read(folder / "summary.json")
    refs = model.references(a.inputs, a.git)
    panel = {
        "reference": refs["base"]["results"],
        "channel4": refs["channel4"]["results"],
    }
    wiki = {"reference": refs["ref"]["wiki"], "channel4": refs["channel_wiki"]}
    service = {}
    for name in model.PROFILES:
        proof = model.summary(folder, refs, name, a.git)
        ev.check(
            proof == summary["profiles"][name], "Different validated model results"
        )
        paths = [folder / name / (tag + ".json") for tag in model.MODES]
        old, new = map(ev.read, paths)
        service[name] = timing(old, new)
        panel[name] = new["results"]
        wiki[name] = new["wiki"]
    return {
        "seed": paired.SEED,
        "draws": paired.REPEATS,
        "panel": {k: ev.fingerprint(v) for k, v in panel.items()},
        "groups": paired.compare_pairs(panel, PAIRS),
        "overall": clustered(panel),
        "changes": {
            f"{x}/{y}": diagnostics.breakdown(panel[x], panel[y]) for x, y in PAIRS
        },
        "wiki_draws": diagnostics.quant.REPEATS,
        "wiki_window": diagnostics.quant.WINDOW,
        "wiki_seed": diagnostics.quant.SEED,
        "wiki": {f"{x}/{y}": diagnostics.corpus(wiki[x], wiki[y]) for x, y in PAIRS},
        "service": service,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=model.OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    d = study(a)
    path = a.folder / "effects.json"
    raw = json.dumps(d, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Changed paired analyses")
    print("5 comparisons, 350 question clusters, 450 responses, 2 x 900 replay times")


if __name__ == "__main__":
    main()
