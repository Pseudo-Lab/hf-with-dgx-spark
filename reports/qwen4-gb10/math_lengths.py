"""Compare natural generation lengths on 100 paired Korean/English math problems.

Keep each translation pair intact in every bootstrap draw. Resample all
problems before conditioning on both models having the strict answer.
The simultaneous band covers the 12 recorded settings and both estimands.
"""

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from operator import itemgetter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quant_choices as q

DRAWS = 8192
SEED = 741
N = 100
OUT = HERE / "math-lengths.json"
LANGS = ("ko", "en")
LABELS = ((1, 1, "both"), (1, 0, "lost"), (0, 1, "gained"), (0, 0, "neither"))


def pairs(cases, rows):
    table = {}
    for (lang, _, problem), entry in zip(cases, rows, strict=True):
        if lang == "kmmlu":
            continue
        _, _, right, length, eos = entry
        q.require(
            lang in LANGS
            and type(problem) is int
            and problem >= 0
            and type(right) is int
            and right in (0, 1)
            and type(length) is int
            and 0 < length <= 384
            and type(eos) is int
            and eos in (0, 1)
            and (eos or length == 384 and not right),
            "Invalid math response or stopping decision",
        )
        row = table.setdefault(problem, {})
        q.require(lang not in row, "Duplicate translation")
        row[lang] = (right, length, eos)
    q.require(
        len(table) == N and all(set(v) == set(LANGS) for v in table.values()),
        "Unpaired translation",
    )
    return {i: [table[i][lang] for lang in LANGS] for i in sorted(table)}


def lengths(paired):
    delta = [y[1] - x[1] for x, y in paired]
    return {
        "answers": len(paired),
        "a": sum(x[1] for x, _ in paired),
        "b": sum(y[1] for _, y in paired),
        "delta": sum(delta),
        "shorter": sum(d < 0 for d in delta),
        "longer": sum(d > 0 for d in delta),
        "median_change": statistics.median(delta) if delta else None,
        "a_capped": sum(1 - x[2] for x, _ in paired),
        "b_capped": sum(1 - y[2] for _, y in paired),
    }


def block(paired):
    return {
        "all": lengths(paired),
        **{
            name: lengths(
                [(a, b) for a, b in paired if (a[0], b[0]) == (first, second)]
            )
            for first, second, name in LABELS
        },
    }


def compare(a, b):
    q.require(list(a) == list(b), "Unmatched problem IDs")
    problems = [list(zip(a[i], b[i], strict=True)) for i in a]
    by_language = {
        lang: block([r[j] for r in problems]) for j, lang in enumerate(LANGS)
    }
    both = [
        tuple(all(value[k][0] for value in pair) for k in (0, 1)) for pair in problems
    ]
    bilingual = {name: both.count((x, y)) for x, y, name in LABELS}
    counts = block([z for pair in problems for z in pair])
    q.require(counts["both"]["answers"] > 0, "No jointly correct answers")
    whole = [[sum(v[side][1] for v in pair) for pair in problems] for side in (0, 1)]
    correct = [
        [sum(v[side][1] for v in pair if v[0][0] and v[1][0]) for pair in problems]
        for side in (0, 1)
    ]
    return {"lengths": counts, "language": by_language, "bilingual": bilingual}, {
        "all": whole,
        "both": correct,
    }


def effect(a, b):
    q.require(a > 0 and b > 0, "Empty length sample")
    return 100 * (b - a) / a


def bootstrap(data):
    rng = random.Random(SEED)
    entries = list(data.items())
    center = {key: effect(sum(a), sum(b)) for key, (a, b) in entries}
    samples = {k: [] for k in center}
    distances = []
    for _ in range(DRAWS):
        select = itemgetter(*(rng.randrange(N) for _ in range(N)))
        worst = 0.0
        for k, (a, b) in entries:
            value = effect(sum(select(a)), sum(select(b)))
            samples[k].append(value)
            worst = max(worst, abs(value - center[k]))
        distances.append(worst)

    def quantile(ordered, p):
        return ordered[math.ceil(p * DRAWS) - 1]

    radius = quantile(sorted(distances), 0.95)
    bands = {}
    for k, values in samples.items():
        values.sort()
        bands[k] = {
            "change_pct": center[k],
            "individual_pct": [quantile(values, p) for p in (0.025, 0.975)],
            "simultaneous_pct": [center[k] - radius, center[k] + radius],
        }
    return radius, bands


def common(data):
    rows = [
        (i, side)
        for i in data["ref"]
        for side in range(len(LANGS))
        if all(table[i][side][0] for table in data.values())
    ]
    q.require(len(rows) > 0, "Empty shared set")
    return {
        "answers": len(rows),
        "language": {
            lang: sum(s == side for _, s in rows) for side, lang in enumerate(LANGS)
        },
        "tokens": {
            k: sum(table[i][s][1] for i, s in rows) for k, table in data.items()
        },
    }


def summary():
    raw = q.collect()
    keys = [r["key"] for r in raw["runs"]]
    q.require(
        keys[0] == "ref" and len(keys) == len(set(keys)) == 13, "Changed setting family"
    )
    data = {r["key"]: pairs(raw["cases"], r["rows"]) for r in raw["runs"]}
    groups = {}
    series = {}
    for key in keys[1:]:
        details, cols = compare(data["ref"], data[key])
        groups[key] = details
        for label, measure in cols.items():
            series[key, label] = measure
    radius, bands = bootstrap(series)
    for (k, which), interval in bands.items():
        groups[k]["lengths"][which].update(interval)
    return {
        "revision": raw["revision"],
        "reference": "ref",
        "source_sha256": hashlib.sha256(
            json.dumps(data, sort_keys=True).encode()
        ).hexdigest(),
        "problems": N,
        "translations": list(LANGS),
        "draws": DRAWS,
        "seed": SEED,
        "common": common(data),
        "contrasts": len(series),
        "family_radius_pct": radius,
        "settings": groups,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = summary()
    if a.write:
        OUT.write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    q.require(json.loads(OUT.read_bytes()) == data, "Changed math comparison")
    print(data["problems"], "paired problems,", data["contrasts"], "contrasts")


if __name__ == "__main__":
    main()
