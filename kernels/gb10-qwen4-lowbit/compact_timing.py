"""Resample question groups, preserving both languages, both orders and each profile."""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import compact_mtp_check as check

import answer_time
import evidence as ev
import holdout
import paired


def contrast(labels, left, right, *, repeats=paired.REPEATS, counts=None):
    """Within a fixed target model, token and correct counts cancel in every ratio."""
    ev.check(
        type(repeats) is int and repeats > 0 and len(left) == len(right) == 2,
        "Expected a paired repeat",
    )
    if counts is None:
        counts = {"": 100, **holdout.COUNTS}
    keys = None

    def combine(samples):
        nonlocal keys
        ev.check(
            all(type(t) is int and t > 0 for row in samples for t in row),
            "Invalid time",
        )
        sums = [a + b for a, b in zip(*samples, strict=True)]
        names, values = answer_time.cluster(labels, sums)
        if keys is None:
            keys = names
        ev.check(
            keys == names and Counter(k for k, _ in names) == counts, "Changed cohort"
        )
        return sums, [v[1] for v in values]

    before, x = combine(left)
    after, y = combine(right)

    def delta(a, b):
        return 100 * (a / b - 1)

    pairs = list(zip(before, after, strict=True))
    return {
        "questions": len(pairs),
        "groups": len(x),
        "faster": sum(b < a for a, b in pairs),
        "slower": sum(b > a for a, b in pairs),
        "both_faster": sum(
            c < a and d < b for a, b, c, d in zip(*left, *right, strict=True)
        ),
        "both_slower": sum(
            c > a and d > b for a, b, c, d in zip(*left, *right, strict=True)
        ),
        "gain_pct": delta(sum(x), sum(y)),
        "order_pct": [delta(sum(a), sum(b)) for a, b in zip(left, right, strict=True)],
        "question_ci95_pct": paired.interval(
            [
                delta(sum(map(x.__getitem__, g)), sum(map(y.__getitem__, g)))
                for g in paired.draws(
                    [counts[k] for k in sorted(counts)], repeats, paired.SEED
                )
            ]
        ),
        "repeats": repeats,
        "seed": paired.SEED,
    }


def build(rows, labels, order):
    out = {}
    for a, b in itertools.pairwise(order):

        def series(name):
            return [
                [z["total_ns"] for z in group["timed"]]
                for group in rows
                if group["arm"] == name
            ]

        out[b] = {"versus": a, **contrast(labels, series(a), series(b))}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    check.q.args(p)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--profile", choices=check.PROFILES, default="channel4")
    p.add_argument("--large-prefix", action="store_true")
    p.add_argument("--write", action="store_true")
    p.set_defaults(git=False)
    a = p.parse_args()
    if a.large_prefix:
        if not hasattr(check, "LARGE"):
            p.error("The large-prefix comparison requires a newer measurement driver")
        order = check.arms(a.profile, prefix=check.LARGE)
        args = {"prefix": check.LARGE}
        default = check.OUT.with_name("compact-large")
    else:
        order = check.arms(a.profile)
        args = {}
        default = check.OUT
    folder = a.folder or default
    d = ev.read(folder / (a.profile + ".json"))
    refs = check.references(a, a.profile)
    stats = check.audit(d, refs, a.profile, False, **args)
    result = build(d["runs"], refs[2]["results"], order)
    for name, c in result.items():
        ref = stats[name]["pooled_speed_percent"]["wall_seconds"]
        ev.check(abs(ref - c["gain_pct"]) < 1e-9, "Pooled speed disagrees")
    dst = folder / (a.profile + "-paired.json")
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if a.write:
        dst.write_text(text)
    ev.check(dst.read_text() == text, "Changed paired statistics")
    print(text)


if __name__ == "__main__":
    main()
