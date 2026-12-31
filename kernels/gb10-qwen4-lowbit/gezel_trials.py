"""Recheck the public Gezel Qwen4 trial counts, paired speed and completed work.

The shipped data contain anonymous scenario totals. Pass --source to rebuild
them from the pinned upstream files. No model, GPU or network is used here.
"""

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean

import evidence as ev
import gezel_chart

ROUND = "2026-12-09-spark-qwen4-sizes"
URL = "https://gezel.com/docs/assets/scorecards/" + ROUND + "/"
PINS = {
    "scorecard-details.json": "039def5d988d536eb880e8e4e2a66867828fd0431d1bd70860eac7ed87e09fc2",
    "paired-analysis.json": "137551ece08e0d03b73b4a07e8ca0cc8aadc264373260a484e58c776fff277ee",
}
FORMAT = {
    "q4": "Q4_K_M",
    "q2": "UD-Q2_K_XL",
    "q3": "UD-Q3_K_XL",
    "q4-ud": "UD-Q4_K_XL",
    "q8": "Q8_0",
}
PARTS = {"core": 11, "productivity": 13, "developer": 10, "complex-work": 9}
LABELS = [
    "passes",
    "elapsed_ms",
    "output_tokens",
    "speed_sum_centi_tps",
    "accepted",
    "drafted",
    "input_tokens",
    "judgment_sum_tenths",
]
FOLDER = (
    Path(__file__).resolve().parents[2] / "reports" / "qwen4-gb10" / "gb10-01" / "gezel"
)
LOCK = "7a9e9b2c3794cf50eebaff645cf38fff8b9114d1b79d38523889b86bda9686ef"


def pinned(folder, name):
    raw = (folder / name).read_bytes()
    ev.check(hashlib.sha256(raw).hexdigest() == PINS[name], "Unrecognized Gezel data")
    return json.loads(raw)


def model(row):
    key = row["modelId"].removeprefix("qwen4-35b-a3b-")
    ev.check(key in FORMAT and row["arm"] == row["modelId"], "Wrong model")
    return key


def values(batch):
    result = []
    for x in batch:
        usage = x["metrics"]["usage"]
        timing = x["metrics"]["derived"]
        eng = x["engine"]
        result.append(
            (
                int(x["success"]),
                x["result"]["durationMs"],
                usage["totalOutputTokens"],
                round(timing["genTokensPerSec"] * 100),
                eng["draftAccepted"],
                eng["draftGenerated"],
                usage["totalInputTokens"],
                None if x["judge"] is None else round(x["judge"]["meanScore"] * 10),
            )
        )
    scores = [row[-1] for row in result]
    ev.check(
        len(scores) == 3 and len({s is None for s in scores}) == 1, "Partial judging"
    )
    return [None if col[0] is None else sum(col) for col in zip(*result, strict=True)]


def digest(source, paired):
    ev.check(
        source["publicationId"] == ROUND and source["complete"] is True,
        "Incomplete study",
    )
    heads = {model(row): row for row in paired["arms"]}
    ev.check(set(heads) == set(FORMAT) and len(paired["arms"]) == 5, "Wrong arms")
    by = defaultdict(dict)
    seen = set()
    for t in source["trials"]:
        key = model(t)
        meta = heads[key]
        engine = t["engine"]
        identity = t["trialId"]
        number = t["round"]
        group = (t["suiteId"], t["scenarioId"])
        bucket = by[key, group]
        ev.check(
            identity not in seen
            and number in ("r1", "r2", "r3")
            and number not in bucket,
            "Repeated trial",
        )
        seen.add(identity)
        ev.check(
            meta["quantization"] == FORMAT[key]
            and engine["drafter"] == meta["drafter"]
            and t["unit"] == "/".join(group)
            and group[0] in PARTS
            and engine["observedSpeculation"] == t["speculation"] == "mtp"
            and (engine["contextTokens"], engine["kvCacheType"], engine["ubatchSize"])
            == (262144, "f16", 512)
            and t["nonModelFailure"] is False
            and type(t["success"]) is bool
            and t["result"]["success"] is t["success"]
            and t["result"]["trialId"] == identity,
            "Wrong model, execution policy or result",
        )
        bucket[number] = t
    groups = sorted({g for _, g in by})
    ev.check(
        Counter(g[0] for g in groups) == PARTS and len(seen) == 645,
        "Incomplete scenario coverage",
    )
    return {
        "url": URL,
        "sha256": PINS,
        "columns": LABELS,
        "suite": [g[0] for g in groups],
        "arms": {key: [values(by[key, g].values()) for g in groups] for key in FORMAT},
    }


def exact(diffs):
    """Two-sided sign-flip probability. Keep integer units through every tie."""
    counts = Counter({0: 1})
    for d in diffs:
        if d:
            after = Counter()
            for k, n in counts.items():
                after[k - d] += n
                after[k + d] += n
            counts = after
    observed = abs(sum(diffs))
    return sum(v for k, v in counts.items() if abs(k) >= observed) / sum(
        counts.values()
    )


def rate_interval(a, b):
    # Resample whole scenarios, keeping 3 repeats, failures and both arms together.
    rng = random.Random(20261209)
    pairs = [(x[0], x[1], y[0], y[1]) for x, y in zip(a, b, strict=True)]
    estimates = []
    for _ in range(10000):
        hit, ms, ref, base = map(
            sum, zip(*rng.choices(pairs, k=len(pairs)), strict=True)
        )
        estimates.append(hit * base / (ref * ms))
    estimates.sort()
    return [estimates[249], estimates[9749]]


def metrics(rows):
    cols = list(zip(*rows, strict=True))
    hits, ms, out, spd, accepted, generated, inputs = map(sum, cols[:7])
    judged = [e for e in cols[7] if e is not None]
    return {
        "passes": hits,
        "trials": 3 * len(rows),
        "elapsed_ms": ms,
        "success_per_hour": hits * 36e5 / ms,
        "output_tokens": out,
        "input_tokens": inputs,
        "acceptance": accepted / generated,
        "judged": len(judged) * 3,
        "score": sum(judged) / (30 * len(judged)) if judged else None,
        "mean_tps": spd / (300 * len(rows)),
    }


def contrast(rows, control):
    paired = list(zip(rows, control, strict=True))

    def ratio(i):
        return geometric_mean(x[i] / y[i] for x, y in paired)

    def delta(i):
        return [x[i] - y[i] for x, y in paired if x[i] is not None]

    rate = metrics(rows)["success_per_hour"] / metrics(control)["success_per_hour"]
    return {
        "speed": ratio(3),
        "time": ratio(1),
        "rate": rate,
        "speed_wins": sum(x[3] > y[3] for x, y in paired),
        "time_wins": sum(x[1] < y[1] for x, y in paired),
        "pass_p": exact(delta(0)),
        "score_p": exact(delta(7)),
        "rate_interval": rate_interval(rows, control),
    }


def statistics(d):
    ids = d["suite"]
    rows = d["arms"]
    ev.check(
        Counter(ids) == PARTS
        and d["columns"] == LABELS
        and set(rows) == set(FORMAT)
        and d["url"] == URL
        and d["sha256"] == PINS,
        "Broken schema",
    )
    stats = {}
    for key, arm in rows.items():
        ev.check(len(arm) == 43, "Missing scenarios")
        for line, base in zip(arm, rows["q4"], strict=True):
            ev.check(
                len(line) == len(LABELS)
                and all(type(v) is int for v in line[:7])
                and 0 <= line[0] <= 3
                and all(v > 0 for v in line[1:7])
                and line[4] <= line[5]
                and (line[7] is None) == (base[7] is None)
                and (line[7] is None or (type(line[7]) is int and 0 <= line[7] <= 300)),
                "Invalid trial totals",
            )
        stats[key] = metrics(arm)
        ev.check(stats[key]["judged"] == 57, "Changed evaluation coverage")
        stats[key]["suites"] = {
            suite: metrics([r for r, s in zip(arm, ids, strict=True) if s == suite])
            for suite in PARTS
        }
        if key != "q4":
            stats[key]["vs_q4"] = contrast(arm, rows["q4"])
    ev.check(sum(s["passes"] for s in stats.values()) == 619, "Changed outcomes")
    return stats


def verify_source(folder):
    paired = pinned(folder, "paired-analysis.json")
    d = digest(pinned(folder, "scorecard-details.json"), paired)
    s = statistics(d)
    for arm in paired["arms"]:
        v = s[model(arm)]
        ev.check(
            (
                v["passes"],
                v["trials"],
                v["judged"],
                v["output_tokens"],
                v["input_tokens"],
            )
            == (
                arm["passes"],
                arm["trials"],
                arm["judged"],
                arm["outputTokens"],
                arm["inputTokens"],
            )
            and round(v["score"], 2) == arm["judgeMean"]
            and round(v["acceptance"], 2) == arm["draftAcceptance"]
            and round(v["elapsed_ms"] / 36e5, 1) == arm["totalHours"],
            "Different trial accounting",
        )
    for item in paired["comparisons"]:
        comp = s[item["a"].removeprefix("qwen4-35b-a3b-")]["vs_q4"]
        for k, v in {
            "speed": item["outputSpeed"]["ratio"],
            "time": item["trialTime"]["ratio"],
            "pass_p": item["pass"]["exact"]["p"],
            "score_p": item["judge"]["exact"]["p"],
        }.items():
            ev.check(
                math.isclose(v, comp[k], abs_tol=1e-12, rel_tol=0),
                "Different paired " + k,
            )
    return d


def rounded(value):
    # The last bits of the platform logarithm can differ across machines.
    if type(value) is float:
        return round(value, 10)
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(x) for x in value]
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.write and not args.source:
        p.error("--write needs both pinned upstream files via --source")
    path = FOLDER / "scenario-totals.json"
    summary = FOLDER / "summary.json"
    d = verify_source(args.source) if args.source else ev.read(path)
    ev.check(ev.fingerprint(d) == LOCK, "Changed Gezel scenario totals")
    results = rounded(statistics(d))
    figure = FOLDER / "throughput.svg"
    svg = gezel_chart.chart(results)
    if args.write:
        path.parent.mkdir(exist_ok=True, parents=True)
        figure.write_text(svg, encoding="utf-8")
        for target, data in ((path, d), (summary, results)):
            target.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    ev.check(
        ev.read(path) == d and ev.read(summary) == results, "Stale benchmark statistics"
    )
    ev.check(figure.read_text(encoding="utf-8") == svg, "Stale Gezel comparison")
    print("Verified 645 Gezel trials across 43 scenarios, 5 quantizations and 3 rounds")


if __name__ == "__main__":
    main()
