"""Paired differences in grades and time per panel, preserving translation pairs."""

import math
from collections import Counter
from itertools import combinations

import answer_time
import evidence as ev
import holdout
import paired


def schedule(totals, repeats=paired.REPEATS):
    """Reuse exactly the same draws for all methods and both languages."""
    subjects = sorted(totals)
    ev.check(
        type(repeats) is int
        and repeats > 0
        and bool(subjects)
        and all(type(n) is int and n > 0 for n in totals.values()),
        "Invalid sampling plan",
    )
    n = totals[""]
    arithmetic = []
    kmmlu = []
    for trial in paired.draws([totals[k] for k in subjects], repeats, paired.SEED):
        arithmetic.append(trial[:n])
        kmmlu.append([j - n for j in trial[n:]])
    return {"ko": arithmetic, "en": arithmetic, "kmmlu": kmmlu}


def samples(labels, times, draws, counts):
    keys, _ = answer_time.cluster(labels, times)
    ev.check(
        Counter(k for k, _ in keys) == counts
        and all(ev.finite(x) and x > 0 for x in times),
        "Invalid questions or time",
    )
    rows = {task: {} for task in draws}
    for x, t in zip(labels, times, strict=True):
        task = x["task"]
        key = (x["subject"] if task == "kmmlu" else "", x["row"])
        ev.check(type(x["correct"]) is bool, "Wrong grade")
        rows[task][key] = (int(x["correct"]), t)
    output = {}
    for task, sets in draws.items():
        table = rows[task]
        output[task] = paired.aggregates([table[k] for k in sorted(table)], sets)
    # Add both responses even though they were drawn as one question.
    output["all"] = [
        (a[0] + b[0] + c[0], a[1] + b[1] + c[1])
        for a, b, c in zip(output["kmmlu"], output["ko"], output["en"], strict=True)
    ]
    return output


def rates(values):
    return [(correct, 60000 * correct / ms) for correct, ms in values]


def interval(a, b, n):
    """The reverse comparison uses negated, exchanged endpoints."""
    changes = [(y - x, v - u) for (x, u), (y, v) in zip(a, b, strict=True)]
    success, speed = zip(*changes, strict=True)
    quality = paired.interval(success)
    goodput = paired.interval(speed)
    raw = [100 * v / n for v in quality] + goodput
    ev.check(all(math.isfinite(x) for x in raw), "Invalid interval")
    return [round(x, 6) for x in raw]


def compare(series, tasks, *, repeats=paired.REPEATS, counts=None):
    counts = counts if counts is not None else {"": 100, **holdout.COUNTS}
    n = counts[""]
    m = sum(counts.values()) - n
    ev.check(
        tasks == {"all": 2 * n + m, "kmmlu": m, "en": n, "ko": n}, "Wrong cohort sizes"
    )
    plan = schedule(counts, repeats)
    data = {k: samples(*values, plan, counts) for k, values in series.items()}
    result = {}
    for task, size in tasks.items():
        points = {k: rates(v[task]) for k, v in data.items()}
        result[task] = {
            a + "/" + b: interval(points[a], points[b], size)
            for a, b in combinations(series, 2)
        }
    return result
