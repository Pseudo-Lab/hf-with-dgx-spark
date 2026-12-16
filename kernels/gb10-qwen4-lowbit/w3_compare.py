"""Paired answer throughput for two calibration-free W3 models and five peers.

The paired estimand is (total wall time / correct) for the old path
divided by that value for the new path. All requests consume wall time.
Redraw translated questions together even though they earn two grades.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import answer_time
import evidence as ev
import h16_answers_check as audit
import holdout
import paired

CACHES = ("ring-mid", "parity-h16")
NAMES = {
    "reference": "Transformers BF16",
    "attn-proj": "KREW 무손실",
    "ring-mid": "KREW W3",
    "parity-h16": "KREW W3 H16",
    "gguf-q4": "llama.cpp Q4",
    "gguf-head": "llama.cpp Q4 + MTP",
    "hibana-7": "Hibana NVFP4",
    "vllm-7": "vLLM NVFP4",
    "hibana-fast-12": "Hibana fast W3",
}
# Include every engine variant with an audited, matching 450-question panel.
PAIRS = (
    ("reference", "attn-proj"),
    *((name, cache) for name in ("attn-proj", *paired.PEERS) for cache in CACHES),
    CACHES,
)


def collect(panel, out, *, git):
    results = paired.load(panel, git=git)
    reference = results["reference"]
    records = panel / "lowbit"
    internal = audit.reference_times(reference, records, panel, git)
    for key in CACHES:
        control, rows = audit.paired_control(
            panel / "parity-model", key, records, reference, git
        )
        data = ev.read(out / (key + ".json"))
        audit.audit(data, control, rows, git=git)
        internal[key] = rows["results"], data["timed"]
    values = {}
    for key, (rows, clocks) in internal.items():
        answer_time.response.match(clocks, rows)
        values[key] = rows, [r["total_ns"] / 1e6 for r in clocks]
    for key in paired.PEERS:
        rows = results[key]["results"]
        values[key] = rows, [r["total_ms"] for r in rows]
    ev.check(values.keys() == NAMES.keys(), "Incomplete peer list")
    return values


def compare(older, newer, x, y):
    """Both columns of paired draws must represent the same problem IDs."""
    left, a = older
    right, b = newer
    linked = list(zip(left, right, a, b, strict=True))
    ev.check(
        linked
        and all(
            all(r[k] == s[k] for k in ("task", "subject", "row", "ids_sha256"))
            for r, s, _, _ in linked
        ),
        "Unmatched inputs or ordering",
    )
    ev.check(
        all(math.isfinite(t) and t > 0 for t in (*a, *b)),
        "Expected positive elapsed milliseconds",
    )
    hits = [sum(r["correct"] for r in rows) for rows in (left, right)]
    ev.check(min(hits) > 0, "Undefined cost per correct answer")
    n = len(left)
    ratios, delta = [], []
    for u, v in zip(x, y, strict=True):
        ratio = paired.ratios(v, u)
        if ratio is not None:
            ratios.append(ratio)
        delta.append(100 * (v[0] - u[0]) / n)
    ev.check(delta and ratios, "No paired replicates")
    return {
        "matches": sum(
            r["output_sha256"] == s["output_sha256"] for r, s, _, _ in linked
        ),
        "faster": sum(h < g for _, _, g, h in linked),
        "gained": sum(s["correct"] and not r["correct"] for r, s, _, _ in linked),
        "lost": sum(r["correct"] and not s["correct"] for r, s, _, _ in linked),
        "delta_pp": 100 * (hits[1] - hits[0]) / n,
        "grade_interval_pp": paired.interval(delta),
        "gain": paired.ratios((hits[1], sum(b)), (hits[0], sum(a))),
        "gain_interval": paired.interval(ratios),
        "undefined": len(delta) - len(ratios),
    }


def assess(series, repeats=paired.REPEATS, *, names=NAMES, pairs=PAIRS):
    ev.check(
        pairs and pairs[0] == ("reference", "attn-proj"),
        "Start with the identical-label control",
    )
    ev.check(series.keys() == names.keys() and repeats > 0, "Incomplete paired study")
    counts = {"": 100, **holdout.COUNTS}
    first, _ = series["reference"]
    ids, _ = answer_time.cluster(*series["reference"])
    ev.check(
        Counter(k for k, _ in ids) == counts and len(first) == 450,
        "Unexpected set of questions",
    )
    draws = list(
        paired.draws([counts[k] for k in sorted(counts)], repeats, paired.SEED)
    )
    resampled, summary = {}, {}
    for name in names:
        labels, times = series[name]
        order, columns = answer_time.cluster(labels, times)
        ev.check(order == ids, "Unaligned draws")
        resampled[name] = paired.aggregates(columns, draws)
        summary[name] = {
            task: answer_time.measure(first, labels, times, task)
            for task in answer_time.TASKS
        }
    effects = []
    for old, new in pairs:
        effects.append(
            {
                "before": old,
                "after": new,
                **compare(series[old], series[new], resampled[old], resampled[new]),
            }
        )
    # Exact paired tests use independent tasks. No pooled McNemar test
    # on 450 answers since the 100 translated pairs are correlated.
    quality = paired.compare_pairs(
        {name: v[0] for name, v in series.items()}, pairs[1:], repeats
    )
    return {
        "repeats": repeats,
        "seed": paired.SEED,
        "clusters": len(ids),
        "rates": summary,
        "pairs": effects,
        "quality": quality,
    }


def report(panel, out, *, git, write):
    from w3_compare_chart import render

    computed = assess(collect(panel, out, git=git))
    for name, content in (
        ("comparisons.json", json.dumps(computed, indent=2, allow_nan=False) + "\n"),
        ("comparisons.svg", render(computed["rates"], NAMES)),
    ):
        path = out / name
        if write:
            path.write_text(content, encoding="utf-8")
        ev.check(path.read_bytes() == content.encode(), "Stale W3 comparison " + name)
    return computed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, default=ev.OUT.parent)
    p.add_argument("--out", type=Path, default=audit.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = report(a.panel, a.out, git=a.git, write=a.write)
    print(
        len(result["pairs"]),
        "paired comparisons and",
        len(result["quality"]),
        "quality tests",
    )
