"""Separate order effects on the W3 crossover. Keep all repeats of a question together."""

import argparse
import json
import math
import random
from pathlib import Path

import evidence as ev
import public_panel as panel
import search_check
import w3_public_check as study
from evidence import check

DRAWS = 8192
SEED = 216
EXCLUDED = (0, 5, 8, 10)


def sample_pair(first, second):
    groups = []
    for a, b in zip(panel.prompts(first), panel.prompts(second), strict=True):
        check(len(a) == len(b) == 2, "Need exactly two tags per order")
        for x, y in zip(a, b, strict=True):
            check(
                all(
                    x[key] == y[key]
                    for key in ("tag", "ids_sha256", "output_sha256", "output_tokens")
                )
                and x["output_tokens"] == 512,
                "Changed input or generation",
            )
        groups.append((search_check.aggregate(a), search_check.aggregate(b)))
    check(len(groups) == 12, "Missing question")
    return groups


def rows(runs):
    check(
        "".join(x["method"] for x in runs) == study.ORDER and len(runs) == 4,
        "Wrong crossover",
    )
    check(frozenset(EXCLUDED) == panel.DRAFT_DEVELOPMENT, "Changed development set")
    samples = [x["public"]["samples"] for x in runs]
    check(
        all(
            samples[0][i]["output_sha256"] == a["output_sha256"]
            for batch in samples[1:]
            for i, a in enumerate(batch)
        ),
        "Output changed between orders",
    )
    return [sample_pair(samples[0], samples[1]), sample_pair(samples[3], samples[2])]


def summarize(groups, indices, metric):
    count = len(indices)
    check(
        count >= 2 and len(set(indices)) == count, "Repeated or insufficient question"
    )
    # All outputs have the same length. The rate ratio therefore reduces
    # to a ratio of sums of seconds, without averaging per-request rates.
    seconds = [
        [(step[i][0][metric], step[i][1][metric]) for i in indices] for step in groups
    ]

    def total(pair):
        return [math.fsum(r[c] for r in pair) for c in (0, 1)]

    before, after = zip(*(total(values) for values in seconds), strict=True)
    x, y = zip(*(total(one) for one in zip(*seconds, strict=True)), strict=True)
    ratio = math.fsum(x) / math.fsum(y)
    rng = random.Random(SEED)
    samples = []
    for _ in range(DRAWS):
        pick = [rng.randrange(count) for _ in indices]
        samples.append(math.fsum(x[i] for i in pick) / math.fsum(y[i] for i in pick))
    samples.sort()
    individual = [[t / u for t, u in step] for step in seconds]
    wins = [sum(a > b for a, b in step) for step in seconds]
    both = sum(all(r > 1 for r in z) for z in zip(*individual, strict=True))
    neither = sum(all(r <= 1 for r in z) for z in zip(*individual, strict=True))
    return {
        "ratio": ratio,
        "n": count,
        "order_ratios": [a / b for a, b in zip(before, after, strict=True)],
        "wins": wins,
        "pooled_wins": sum(a > b for a, b in zip(x, y, strict=True)),
        "both": both,
        "neither": neither,
        "split": count - both - neither,
        "interval": [samples[math.ceil(p * DRAWS) - 1] for p in (0.025, 0.975)],
        "questions": {
            str(k): [step[i] for step in individual] for i, k in enumerate(indices)
        },
    }


def compute(data, base):
    pairs = rows(data["runs"])
    out = {}
    for name, metric in [("decode", "decode_s"), ("end_to_end", "total_s")]:
        all_q = summarize(pairs, list(range(12)), metric)
        control = base[name + "_ratio"]
        check(
            math.isclose(all_q["ratio"], control["primary_over_row"], rel_tol=1e-12)
            and all_q["pooled_wins"] == control["primary_faster_prompts"],
            "Changed aggregation",
        )
        subset = summarize(pairs, [i for i in range(12) if i not in EXCLUDED], metric)
        out[name] = {"all": all_q, "other": subset}
    return {
        "source": data["verified"],
        "omitted": list(EXCLUDED),
        "seed": SEED,
        "draws": DRAWS,
        **out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=study.OUT)
    p.add_argument("--inputs", type=Path, default=study.OUT.parent)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    d = ev.read(a.folder / "public.json")
    main = study.verify(d, *study.controls(a.inputs, a.records, a.git), a.git)
    check(main == ev.read(a.folder / "public-summary.json"), "Wrong parent")
    result = compute(d, main)
    path = a.folder / "public-order.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    check(ev.read(path) == result, "Crossover changed")
    print(result["decode"]["all"]["ratio"], result["end_to_end"]["other"]["interval"])
