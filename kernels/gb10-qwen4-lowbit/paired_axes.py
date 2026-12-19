"""Matched two-by-two changes in exact grades and wall cost.

Order: neither change, first only, second only, both. Compare the effect of
each switch at both levels of the other switch. This is a descriptive
analysis of one timed pass. Resampling answers does not estimate GPU noise.
"""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import answer_time
import bloomery_cross as cross
import evidence as ev
import external_summary
import holdout
import paired
import w3_compare

BLOOMERY = ("base-batch", "base-step", "df-batch", "df-step")
EDGES = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3))


def interactions(correct, n):
    """Numerators in 00, 10, 01, 11 order. Return percentage points."""
    a, b, c, d = correct
    return {
        "first": 50 * ((b - a) + (d - c)) / n,
        "second": 50 * ((c - a) + (d - b)) / n,
        "interaction": 100 * ((d - c) - (b - a)) / n,
    }


def patterns(rows):
    counts = Counter()
    for group in zip(*rows, strict=True):
        for a, b in combinations(group, 2):
            external_summary.row_valid(b, a)
        counts["".join("1" if t["correct"] else "0" for t in group)] += 1
    return dict(sorted(counts.items()))


def compare(docs, order, repeats=paired.REPEATS):
    ev.check(
        len(order) == len(set(order)) == 4 and docs.keys() == set(order),
        "Expected four different cells",
    )
    rows = [docs[key]["answers"]["results"] for key in order]
    histogram = patterns(rows)
    counts = {"": 100, **holdout.COUNTS}
    draws = list(
        paired.draws([counts[k] for k in sorted(counts)], repeats, paired.SEED)
    )
    series, sampled, totals = [], [], []
    reference = None
    for key, panel in zip(order, rows, strict=True):
        clocks = docs[key]["clocks"]
        times = [t["total_ns"] / 1e6 for t in clocks]
        ev.check(
            len(panel) == 450
            and ev.fingerprint([r["ids_sha256"] for r in panel]) == holdout.INPUT_SHA
            and all(r["total_ms"] == t for r, t in zip(panel, times, strict=True)),
            "Mismatched input or duration",
        )
        keys, units = answer_time.cluster(panel, times)
        if reference is None:
            reference = keys
        ev.check(
            keys == reference and Counter(k for k, _ in keys) == counts,
            "Unexpected problem or translation pair",
        )
        series.append((panel, times))
        sampled.append(paired.aggregates(units, draws))
        totals.append(sum(item[0] for item in units))
    population = interactions(totals, 450)
    boot = [
        interactions([s[0] for s in draw], 450) for draw in zip(*sampled, strict=True)
    ]
    effects = {
        name: {"pp": value, "interval_pp": paired.interval([v[name] for v in boot])}
        for name, value in population.items()
    }
    edges = [
        {
            "before": order[i],
            "after": order[j],
            **w3_compare.compare(series[i], series[j], sampled[i], sampled[j]),
        }
        for i, j in EDGES
    ]
    # Four outcomes per comparison. Do not treat translations as independent
    # observations in one pooled exact test.
    tests = paired.compare_pairs(
        {"reference": rows[0], **dict(zip(order, rows, strict=True))},
        [(order[i], order[j]) for i, j in EDGES],
        repeats,
    )
    fields = (
        "metric",
        "baseline",
        "candidate",
        "n",
        "gained",
        "lost",
        "p_exact",
        "p_holm",
    )
    return {
        "order": list(order),
        "records": [docs[k]["verified"] for k in order],
        "repeats": repeats,
        "seed": paired.SEED,
        "units": len(reference),
        "answers": sum(histogram.values()),
        "patterns": histogram,
        "correct": totals,
        "effects": effects,
        "pairs": edges,
        "tests": [{k: test[k] for k in fields} for test in tests],
    }


def bloomery(panel, git):
    ref = cross.first.controls(panel, git)
    parent = panel / "bloomery"
    isolated = ev.read(parent / "last-id.json")
    cross.first.audit(isolated, ref, git)
    folder = parent / "cross"
    docs = {k: ev.read(folder / (k + ".json")) for k in BLOOMERY}
    for key, d in docs.items():
        cross.audit_arm(d, key, isolated, ref[0]["base"], git)
    ev.check(len({d["commit"] for d in docs.values()}) == 1, "Mixed revisions")
    cross.tables_for({**ref[0], **docs}, isolated, ev.read(folder / "positions.json"))
    return folder, docs, BLOOMERY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=cross.bc.OUT.parent)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    folder, docs, order = bloomery(a.panel, a.git)
    result = compare(docs, order)
    data = json.dumps(result, allow_nan=False, indent=2) + "\n"
    dst = folder / "effects.json"
    if a.write:
        dst.write_text(data)
    ev.check(dst.read_text() == data, "Stale paired effects")
    print(result["order"], result["correct"], result["effects"])


if __name__ == "__main__":
    main()
