"""Reproduce paired differences on the preselected GB10 answer panel.

No models, accelerators, downloads, raw answers or numerical libraries
are needed. Run the original record and control validators before resampling.
"""

import argparse
import csv
import io
import json
import random
from collections import Counter
from itertools import accumulate
from pathlib import Path

import community_summary as cs
import evidence as ev
import external_summary as es
import final_summary as fs
import holdout

INTERNAL = (
    "reference",
    "lossless-plus",
    "compact-fast",
    "channel-3",
    "channel-4",
    "coupled-4",
)
PEERS = ("gguf-q4", "gguf-head", "hibana-7", "vllm-7", "hibana-fast-12")
ALL = INTERNAL + PEERS
# Use every peer for each of the four KREW low-bit candidates. Keep
# controls comparing quantizers separate from external implementation changes.
PAIRS = (
    *(("reference", name) for name in ALL[1:]),
    *((peer, name) for peer in PEERS for name in INTERNAL[2:]),
    ("channel-3", "channel-4"),
    ("channel-4", "coupled-4"),
    ("gguf-q4", "gguf-head"),
    ("hibana-7", "vllm-7"),
)
METRICS = ("kmmlu", "ko", "en", "both")
REPEATS = 8192
SEED = 74119


def holm(p):
    """Step down through increasing two-sided p-values. Preserve the family."""
    ev.check(all(ev.finite(x) and 0 <= x <= 1 for x in p), "Invalid probability")
    order = sorted(range(len(p)), key=lambda i: p[i])
    adjusted = [0.0] * len(p)
    for i, v in zip(
        order,
        accumulate(((len(p) - j) * p[i] for j, i in enumerate(order)), max),
        strict=True,
    ):
        adjusted[i] = min(v, 1.0)
    return adjusted


def outcomes(rows):
    tasks = {k: {} for k in METRICS}
    for x in rows:
        task = x["task"]
        key = (x["subject"], x["row"]) if task == "kmmlu" else x["row"]
        ev.check(task in holdout.LIMITS and key not in tasks[task], "Repeated question")
        tasks[task][key] = (int(x["correct"]), x["length"])
    ev.check(tasks["ko"].keys() == tasks["en"].keys(), "Missing translation pair")
    for k, (ok, length) in tasks["ko"].items():
        en, tokens = tasks["en"][k]
        tasks["both"][k] = (ok * en, tokens + length)
    return tasks


def draws(sizes, repeats, seed):
    """Keep every subject count fixed. Share each draw across all methods."""
    rng = random.Random(seed)
    for _ in range(repeats):
        start = 0
        result = []
        for count in sizes:
            result.extend(rng.choices(range(start, start + count), k=count))
            start += count
        yield result


def interval(series):
    # Interpolate at (n-1)*p, independent of numerical libraries.
    ordered = sorted(series)
    if not ordered:
        return None

    def percentile(q):
        i, rem = divmod((len(series) - 1) * q, 40)
        return (
            ordered[i]
            if not rem
            else ordered[i] + (ordered[i + 1] - ordered[i]) * rem / 40
        )

    return [percentile(1), percentile(39)]


def aggregates(table, samples):
    successes = [x[0] for x in table]
    costs = [x[1] for x in table]
    return [
        (sum(map(successes.__getitem__, i)), sum(map(costs.__getitem__, i)))
        for i in samples
    ]


def ratios(ref, other):
    # Compute from totals, so wrong or unparseable answers still incur cost.
    good0, total0 = ref
    good, total = other
    return total * good0 / (good * total0) if good and good0 else None


def contrast(left, right, before, after):
    ev.check(len(left) == len(right) > 0, "Expected aligned question pairs")

    def total(rows):
        return sum(v[0] for v in rows), sum(v[1] for v in rows)

    x, y = total(left), total(right)
    discordance = ev.transitions(
        [{"correct": bool(t[0])} for t in left],
        [{"correct": bool(t[0])} for t in right],
    )
    boot = list(zip(before, after, strict=True))
    n = len(left)
    costs = [r for a, b in boot if (r := ratios(a, b)) is not None]
    return {
        "n": n,
        "old_correct": x[0],
        "new_correct": y[0],
        "gained": discordance["wrong_to_correct"],
        "lost": discordance["correct_to_wrong"],
        "p_exact": discordance["mcnemar_p"],
        "delta_pp": 100 * (y[0] - x[0]) / n,
        "delta_interval_pp": interval([100 * (b[0] - a[0]) / n for a, b in boot]),
        "cost_ratio": ratios(x, y),
        "cost_interval": interval(costs),
        "undefined_cost_draws": len(boot) - len(costs),
    }


def compute(panel, repeats=REPEATS):
    ev.check(set(panel) == set(ALL) and repeats > 0, "Incomplete comparison")
    return compare_pairs(panel, PAIRS, repeats)


def compare_pairs(panel, pairs, repeats=REPEATS):
    """Run one family of comparisons on the same four stratified draws."""
    ev.check(
        "reference" in panel
        and type(repeats) is int
        and repeats > 0
        and pairs
        and len(set(pairs)) == len(pairs)
        and all(a != b and a in panel and b in panel for a, b in pairs),
        "Invalid paired contrasts",
    )
    tasks = {name: outcomes(rows) for name, rows in panel.items()}
    results = []
    for metric in METRICS:
        keys = sorted(tasks["reference"][metric])
        ev.check(
            all(set(keys) == set(t[metric]) for t in tasks.values()),
            "Different questions",
        )
        if metric == "kmmlu":
            counts = Counter(k[0] for k in keys)
            ev.check(counts == holdout.COUNTS, "Different KMMLU strata")
            sizes = [counts[k] for k in sorted(counts)]
        else:
            ev.check(len(keys) == 100, "Missing arithmetic questions")
            sizes = [100]
        index = list(draws(sizes, repeats, SEED))
        values = {name: [t[metric][k] for k in keys] for name, t in tasks.items()}
        sampled = {name: aggregates(column, index) for name, column in values.items()}
        for baseline, name in pairs:
            result = contrast(
                values[baseline], values[name], sampled[baseline], sampled[name]
            )
            results.append(
                dict(metric=metric, baseline=baseline, candidate=name, **result)
            )
    for row, p in zip(results, holm([t["p_exact"] for t in results]), strict=True):
        row["p_holm"] = p
    return results


def load(folder, *, git):
    ev.check(set(PEERS) == es.ALLOWED, "Different external panel")
    reference = ev.read(folder / "holdout/reference.json")
    histories = {}
    workload = None
    for name in ALL:
        fn = name + ".json"
        if name in INTERNAL:
            row = ev.read(folder / "holdout" / fn)
            ev.check(
                row["profile"] == name
                and row["engine"] == ("native" if name == "reference" else "mtp2"),
                "Unexpected decoder",
            )
            fs.audit(row, reference, ev.read(folder / "lowbit" / fn), git)
        else:
            row = ev.read(folder / "external" / fn)
            es.audit(row, name, ev.read(folder / cs.OUT.name / fn), reference)
            if workload is None:
                workload = row["workload"]
            ev.check(row["workload"] == workload, "Different engine inputs")
        histories[name] = row
    return histories


def export(folder, *, git, write):
    records = load(folder, git=git)
    results = compute({name: v["results"] for name, v in records.items()})
    report = {
        "seed": SEED,
        "resamples": REPEATS,
        "input_sha256": holdout.INPUT_SHA,
        "records": {name: v["verified"] for name, v in records.items()},
        "contrasts": results,
    }
    csv_data = io.StringIO()
    fields = list(results[0])
    w = csv.DictWriter(csv_data, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(results)
    for filename, contents in [
        ("paired.json", json.dumps(report, indent=2, allow_nan=False) + "\n"),
        ("paired.csv", csv_data.getvalue()),
    ]:
        path = folder / filename
        if write:
            path.write_text(contents)
        ev.check(path.read_text() == contents, "Stale " + filename)
    print(
        len(records), "paths", len(results), "paired comparisons", REPEATS, "resamples"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=ev.OUT.parent)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    export(args.folder, git=args.git, write=args.write)
