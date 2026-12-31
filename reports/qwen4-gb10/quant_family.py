"""Matched BF16 contrasts for the original 17 and the expanded set of 22 alternatives.

All 450 rows have equal weight. Permuting the model labels for an arithmetic
question swaps both language versions. Condition on the observed unsigned
differences; zero-difference clusters can be omitted from the sign distribution.
"""

import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

import quant_choices as panel

DEST = Path(__file__).with_name("quant-family.json")
FAMILY = tuple(
    f + b
    for b in "23"
    for f in ("pair", "same", "walsh", "sign128", "walsh128", "cross128")
) + ("mix2", "mix3", "cross2", "repair320", "repair2048")
check = panel.require


def exact(deltas):
    """Two-sided label exchange, counting exact integer masses on a lattice."""
    check(
        deltas and all(type(v) is int and abs(v) <= 2 for v in deltas),
        "Bad cluster difference",
    )
    one, two = (sum(abs(v) == k for v in deltas) for k in (1, 2))
    obs = abs(sum(deltas))
    # The signed difference with j positive singletons and k positive
    # double changes is (2*j-one) + 2*(2*k-two).
    tail = sum(
        math.comb(one, j) * math.comb(two, k)
        for j in range(one + 1)
        for k in range(two + 1)
        if abs(2 * j - one + 4 * k - 2 * two) >= obs
    )
    return Fraction(tail, 1 << (one + two))


def holm(probabilities):
    """Step down by exact probability. Return values in the original order."""
    m = len(probabilities)
    check(
        m and all(isinstance(x, Fraction) and 0 <= x <= 1 for x in probabilities),
        "Bad probabilities",
    )
    q = [None] * m
    step = Fraction(0)
    for j, i in enumerate(sorted(range(m), key=probabilities.__getitem__)):
        step = max(step, probabilities[i] * (m - j))
        q[i] = min(Fraction(1), step)
    return q


def groups(cases):
    tasks = Counter()
    rows = {}
    for task, subject, item in cases:
        check(
            task in ("kmmlu", "ko", "en") and type(item) is int and item >= 0,
            "Unknown question",
        )
        key = (subject, item) if task == "kmmlu" else (None, item)
        row = rows.setdefault(key, set())
        check(task not in row, "Duplicate question")
        row.add(task)
        tasks[task] += 1
        yield key
    check(
        tasks == {"kmmlu": 250, "ko": 100, "en": 100}
        and len(rows) == 350
        and all(
            r == ({"kmmlu"} if k[0] is not None else {"ko", "en"})
            for k, r in rows.items()
        ),
        "Expected 250 choices and 100 translation pairs",
    )


def compare(keys, ref, arm):
    counts = Counter()
    gains = losses = both = neither = same = scores = 0
    for key, a, b in zip(keys, ref, arm, strict=True):
        for row in (a, b):
            check(
                len(row) == 5
                and all(type(x) is int and x >= 0 for x in row)
                and row[2] in (0, 1)
                and row[3] > 0
                and row[4] in (0, 1),
                "Invalid encoded output",
            )
        check(a[0] != b[0] or a[2:] == b[2:], "Identical output graded differently")
        check(a[1] != b[1] or a == b, "Identical logits changed generation")
        old, new = a[2], b[2]
        counts[key] += new - old
        both += old == new == 1
        neither += old == new == 0
        gains += new > old
        losses += new < old
        same += a[0] == b[0]
        scores += a[1] == b[1]
    diffs = list(counts.values())
    check(
        sum(diffs) == gains - losses
        and len(diffs) == 350
        and gains + losses + both + neither == 450,
        "Incomplete pairing",
    )
    return {
        "correct": both + gains,
        "reference": both + losses,
        "delta_pp": 100 * (gains - losses) / 450,
        "both": both,
        "neither": neither,
        "gained": gains,
        "lost": losses,
        "same_ids": same,
        "same_scores": scores,
        "clusters": {str(k): diffs.count(k) for k in range(-2, 3)},
    }, exact(diffs)


def expanded(data):
    names = FAMILY + tuple(panel.PACKETS)
    check(len(set(names)) == len(names) == 22, "Expected all 22 alternatives")
    check({v["key"] for v in data["runs"]} == {"ref", *names}, "Changed comparison set")
    return audit(data, family=names)


def audit(data, *, family=FAMILY):
    check(
        data["revision"] == panel.REV and data["parameters"] == panel.PARAMETERS,
        "Wrong model",
    )
    keys = list(groups(data["cases"]))
    records = {}
    for record in data["runs"]:
        key = record["key"]
        check(key not in records, "Repeated model")
        records[key] = record["rows"]
    check(set(records) >= {"ref", *family}, "Missing comparison in this family")
    summaries = {}
    raw = []
    for name in family:
        summary, p = compare(keys, records["ref"], records[name])
        summaries[name] = summary
        raw.append(p)
    for row, p, q in zip(summaries.values(), raw, holm(raw), strict=True):
        row.update(p=float(p), holm=float(q))
    return {
        "control": "ref",
        "clusters": len(set(keys)),
        "rows": len(keys),
        "tests": len(raw),
        "effects": summaries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    data = panel.collect(extended=True, include_packets=True)
    result = audit(data)
    sensitivity = expanded(data)
    extra = DEST.with_name("quant-expanded.json")
    if a.write:
        extra.write_text(json.dumps(sensitivity, indent=2, allow_nan=False) + "\n")
    check(json.loads(extra.read_bytes()) == sensitivity, "Stale expanded summary")
    print(sensitivity["tests"], "exploratory contrasts", sensitivity["effects"]["mix2"])
    if a.write:
        DEST.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    check(json.loads(DEST.read_bytes()) == result, "Stale family summary")
    print(result["tests"], "contrasts", result["effects"]["mix2"])
