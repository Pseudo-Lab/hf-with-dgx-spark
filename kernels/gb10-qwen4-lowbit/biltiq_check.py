"""Recompute the single-request comparison with the pinned BiltIQ text subset."""

import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import median

import biltiq_peer as peer
import context_check as base
import evidence as ev
import retrieval_check
import search_check

SOURCES = base.SOURCES | {
    "biltiq_peer.py",
    "biltiq_check.py",
    "biltiq_weights.py",
    "biltiq_run.py",
    "holdout.py",
}
OUT = ev.OUT.parent / "biltiq"
PROFILES = base.PROFILES
GROUPS = {
    "text": peer.SUBSET,
    "math": peer.GSM,
    "order": peer.ORDERS,
    "nonoverlap": [case for case in peer.SUBSET if case not in peer.OVERLAP],
}


def orders(profile):
    ev.check(profile in PROFILES, "Unknown policy")
    return (
        [peer.SUBSET] if profile == base.REFERENCE else [peer.SUBSET, peer.SUBSET[::-1]]
    )


def proofs(rows, cases, expected):
    tokens = state = 0
    for row, case in zip(rows, cases, strict=True):
        key = case["case"]
        n = row["tokens"]
        limit = peer.limit(key)
        ev.check(
            row["case"] == key
            and type(n) is int
            and 1 < n <= limit
            and type(row["eos"]) is bool
            and (row["eos"] or n == limit)
            and case["prompt_tokens"] + limit <= peer.CAPACITY,
            "Bad generation",
        )
        ev.sha(row["output"])
        ev.sha(row["logits"])
        state += ev.cache_size(row["cache"], case["prompt_tokens"] + n - 1)
        peer.grade(key, row["answer"], case["label"])
        tokens += n
    if expected is not None:
        ev.check(
            ev.fingerprint(rows) == ev.fingerprint(expected),
            "Changed IDs, logits, text or final cache",
        )
    return {
        "tokens": tokens,
        "logits": tokens * ev.V,
        "cache": state,
        "eos": sum(x["eos"] for x in rows),
    }


def sample(row, ref, native):
    n = ref["tokens"]
    times = tuple(row[k + "_ns"] for k in ("first", "last", "total"))
    ev.check(
        row["case"] == ref["case"]
        and row["output"] == ref["output"]
        and type(row["tokens"]) is int
        and row["tokens"] == n
        and row["cache"] == (None if native else ev.fingerprint(ref["cache"]))
        and all(type(t) is int for t in times)
        and 0 < times[0] < times[1] <= times[2],
        "Changed timed request",
    )
    if native:
        ev.check(row["events"] == [] and "series_blocks" not in row, "Unexpected draft")
    else:
        base.dash.events(row["events"], n, peer.limit(ref["case"]), "series")
        blocks = row["series_blocks"]
        ev.check(
            type(blocks) is int
            and 0 <= blocks <= sum(x[0] == 15 for x in row["events"]),
            "Series count",
        )
    return {
        "case": row["case"],
        "tokens": n,
        "first_s": times[0] / 1e9,
        "total_s": times[-1] / 1e9,
    }


def validate(data, a, profile, cases, reference):
    ref, control, sha = base.identities(a, profile)
    retrieval_check.provenance(data, ref, SOURCES, a.git, builds=search_check.BUILDS)
    native = profile == base.REFERENCE
    ev.check(
        data["profile"] == profile
        and data["storage"] == base.storage(profile)
        and data["revision"] == peer.weights.CURRENT
        and data["upstream"] == peer.PUBLIC
        and data["weights"] == peer.WEIGHTS
        and data["target"] == ev.fingerprint(control["traces"])
        and data["cache"] == sha
        and data["reference"] == (None if native else reference["verified"])
        and data["capacity"] == peer.CAPACITY
        and data["thinking"] is False
        and type(data["peak"]) is int
        and data["peak"] > 0,
        "Changed execution setup",
    )
    peer.inputs(data["prompts"])
    for x, row in zip(data["prompts"], cases, strict=True):
        key = row["case"]
        ev.check(
            x["prompt"] == row["prompt"]
            and x["prompt_tokens"] == row["prompt_tokens"]
            and x["case"] == key
            and x["limit"] == peer.limit(key),
            "Prompt mismatch",
        )
    if native:
        ev.check(
            data["draft"] is data["settings"] is data["control"] is None
            and data["prefill_bytes"] == 0,
            "Bad native setup",
        )
        expected = None
    else:
        cfg = base.policy(profile)
        ev.check(
            data["settings"] == base.common.settings(profile, "rust")
            and data["draft"]
            == {
                "configuration": cfg,
                "layout": base.common.layout(cfg["ko_prefix"]),
                "layers": 4,
            }
            and data["prefill_bytes"] == base.common.greedy_check.RESIDENT,
            "Changed acceleration",
        )
        if profile == base.DENSE:
            ev.check(data["control"] is None, "Wrong control")
            expected = reference["proof"]
        else:
            expected = data["control"]
            ev.check(isinstance(expected, list), "Missing packed baseline")
            proofs(expected, cases, None)
    details = proofs(data["proof"], cases, expected)
    by_key = {x["case"]: x for x in data["proof"]}
    samples = []
    for rows, order in zip(data["runs"], orders(profile), strict=True):
        samples.append(
            [sample(r, by_key[k], native) for r, k in zip(rows, order, strict=True)]
        )
    return details, samples


def stats(rows, keys, grades):
    timed = [r for r in rows if r["case"] in keys]
    ev.check(sorted(keys) == sorted(x["case"] for x in timed), "Timing membership")
    counts = sum(x["tokens"] for x in timed)
    seconds = sum(x["total_s"] for x in timed)
    correct = sum(grades[k] for k in keys)
    return {
        "tokens": counts,
        "seconds": seconds,
        "correct_min": 60 * correct / seconds,
        "all": counts / seconds,
        "ttft_ms": median(x["first_s"] for x in timed) * 1e3,
        "median_s": median(x["total_s"] for x in timed),
        "median_decode": median(
            (x["tokens"] - 1) / (x["total_s"] - x["first_s"]) for x in timed
        ),
    }


def paired(old, new, old_text, new_text):
    lost = [k for k in peer.SUBSET if old[k] and not new[k]]
    won = [k for k in peer.SUBSET if new[k] and not old[k]]
    n = len(lost) + len(won)
    p = min(
        1.0,
        2 * sum(math.comb(n, i) for i in range(min(len(lost), len(won)) + 1)) / 2**n,
    )
    return {
        "gained": won,
        "lost": lost,
        "same_text": sum(old_text[k] == new_text[k] for k in peer.SUBSET),
        "exact_mcnemar_p": p,
    }


def regrade(root, profile, proof):
    raw = ev.read(root / (profile + ".json"))
    for item, entry in zip(raw, proof, strict=True):
        ids = item["ids"]
        key = entry["case"]
        ev.check(
            item["case"] == key
            and isinstance(ids, list)
            and len(ids) == entry["tokens"]
            and all(type(x) is int and 0 <= x < ev.V for x in ids)
            and peer.string_hash(json.dumps(ids)) == entry["output"]
            and peer.assess(key, item["reply"]) == entry["answer"],
            "Private answer mismatch",
        )


def summarize(cases, answers, runs):
    grades = {}
    hashes = {}
    metrics = {}
    for name, samples in runs.items():
        first = {}
        secondary = {}
        text = {}
        for case, row in zip(cases, answers[name], strict=True):
            k = case["case"]
            first[k], secondary[k] = peer.grade(k, row, case["label"])
            text[k] = row["text"]
        grades[name] = first
        hashes[name] = text
        metrics[name] = {
            group: {
                "n": len(keys),
                "correct": sum(first[k] for k in keys),
                "diagnostic": sum(secondary[k] for k in keys),
                "misses": [k for k in keys if not first[k]],
                "runs": [stats(r, keys, first) for r in samples],
            }
            for group, keys in GROUPS.items()
        }
    return {
        "scores": metrics,
        "paired": {
            x + "-to-" + y: paired(grades[x], grades[y], hashes[x], hashes[y])
            for x, y in itertools.combinations(runs, 2)
        },
    }


def review(a):
    cases = peer.audit(a.folder)
    answers = {name: [r[name]["answer"] for r in cases] for name in peer.PEERS}
    runs = {
        name: [[{"case": r["case"], **r[name]} for r in cases]] for name in peer.PEERS
    }
    reference = None
    counts = {}
    for profile in PROFILES:
        data = ev.read(a.folder / (profile + ".json"))
        counts[profile], runs[profile] = validate(data, a, profile, cases, reference)
        if profile == base.REFERENCE:
            reference = data
        answers[profile] = [r["answer"] for r in data["proof"]]
        if a.regrade:
            regrade(a.regrade, profile, data["proof"])
    return {"verified": counts, **summarize(cases, answers, runs)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument(
        "--regrade", type=Path, help="local replies and token IDs, kept private"
    )
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    base.common.q.args(p)
    a = p.parse_args()
    result = review(a)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    ev.check(ev.fingerprint(result) == ev.fingerprint(ev.read(path)), "Changed summary")
    for name, row in result["scores"].items():
        full = row["text"]
        print(
            name,
            full["correct"],
            "of",
            full["n"],
            "tokens/s",
            *[round(r["all"], 3) for r in full["runs"]],
        )


if __name__ == "__main__":
    main()
