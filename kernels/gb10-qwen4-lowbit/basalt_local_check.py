"""Validate the paired full-vocabulary comparisons against the public replay."""

import argparse
import json
import math
import random
from functools import lru_cache
from pathlib import Path

import basalt_quality_check as prior
import evidence as ev
import retrieval_check
import search_check

FOLDER = ev.OUT.parent / "basalt-local"
BASE = prior.PROFILES[1]
PROFILES = prior.PROFILES[1:]
SOURCES = prior.SOURCES | {
    "basalt_distribution.py",
    "basalt_local_check.py",
    "basalt_local_run.py",
    "basalt_local_launch.py",
}
BANDS = ("tie", "narrow", "medium", "wide")
CROSS = (
    "both_public",
    "base_public",
    "candidate_public",
    "neither_equal",
    "neither_different",
)
HITS = ("both_correct", "base_wins", "candidate_wins")
TIES = ("base_in_candidate_ties", "candidate_in_base_ties")
VALUES = ("kl", "reverse_kl", "tv", "base_nll", "candidate_nll")
COUNTS = (
    "different_logits",
    "different_rows",
    "top1",
    *CROSS,
    *HITS,
    *TIES,
    *BANDS,
    *(k + "_changed" for k in BANDS),
)
FOLDS = (0, 1)


@lru_cache(maxsize=6)
def public(inputs, profile, git):
    d = ev.read(inputs / "basalt-quality" / (profile + ".json"))
    prior.audit(d, inputs, profile, git)
    return d


def partition(rows, fold):
    ev.check(type(fold) is int and fold in FOLDS, "Wrong half")
    # Split at a conversation boundary nearest half the assistant rows.
    answered = 0
    n = sum(r["answers"] for r in rows)
    for i, row in enumerate(rows):
        if 2 * answered + row["answers"] >= n:
            return rows[:i] if fold == 0 else rows[i:]
        answered += row["answers"]
    raise ValueError("Missing answer positions")


def selected(inputs, profile, fold, git):
    rows = public(inputs, profile, git)["scores"]
    if profile == BASE:
        ev.check(
            rows == public(inputs, "reference", git)["scores"],
            "Full-precision fast path differs from stock",
        )
    return partition(rows, fold)


def validate(m, a, b):
    n = a["answers"]
    ev.check(
        set(m) == set(COUNTS + VALUES)
        and all(type(m[k]) is int and m[k] >= 0 for k in COUNTS)
        and all(
            type(m[k]) is float and math.isfinite(m[k]) and m[k] >= -1.0e-10
            for k in VALUES
        ),
        "Invalid local metrics",
    )
    ev.check(
        m["tv"] <= n
        and 2 * m["tv"] ** 2 <= n * min(m["kl"], m["reverse_kl"]) + 1.0e-8 * n
        and m["different_rows"] <= n
        and m["different_rows"] <= m["different_logits"] <= m["different_rows"] * ev.V
        and n - m["top1"] <= m["different_rows"],
        "Invalid probabilities or bit counts",
    )
    ev.check(
        sum(m[k] for k in CROSS) == n
        and m["both_public"] + m["neither_equal"] == m["top1"]
        and m["both_public"] + m["base_public"] == a["top1"]
        and m["both_public"] + m["candidate_public"] == b["top1"],
        "Public and local argmax disagree",
    )
    ev.check(
        m["both_correct"] <= m["top1"]
        and m["base_wins"] + m["candidate_wins"] <= n - m["top1"]
        and all(m["top1"] <= m[k] <= n for k in TIES)
        and sum(m[k] for k in BANDS) == n
        and all(m[k + "_changed"] <= m[k] for k in BANDS)
        and sum(m[k + "_changed"] for k in BANDS) == n - m["top1"],
        "Incorrect tie, hit or margin statistics",
    )
    for key, row in (("base_nll", a), ("candidate_nll", b)):
        # The public top-K lacks a target on exactly one row. Allow
        # log_softmax roundoff on every other target.
        tol = 2e-5 * n
        ev.check(
            m[key] >= row["nll"] - tol
            and (row["targets"] < n or abs(m[key] - row["nll"]) <= tol),
            "Target loss does not match the public replay",
        )


def filename(folder, profile, fold):
    return folder / f"{profile}-{fold}.json"


def audit(d, inputs, profile, fold, git, baseline):
    ref, source, anchor = prior.target(inputs, profile, git)
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["source"] == source
        and d["profile"] == profile
        and d["fold"] == fold
        and d["public"] == public(inputs, profile, git)["verified"]
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and 0 < d["peak"] < 110 * 2**30,
        "Different reference or environment",
    )
    prior.payload(d, anchor, profile)
    records = d["records"]
    keys = ["index", "bf16", "lanes"]
    if profile == BASE:
        ev.check(baseline is None and "baseline" not in d, "Unexpected comparator")
        keys.append("assistant")
    else:
        ev.check(
            d["baseline"] == baseline["verified"] and d["build"] == baseline["build"],
            "Wrong parent run",
        )
        keys.append("values")
    left = selected(inputs, BASE, fold, git)
    right = selected(inputs, profile, fold, git)
    out = []
    for row, a, b in zip(records, left, right, strict=True):
        ev.check(
            set(row) == set(keys)
            and all(row[k] == b[k] for k in keys[:3])
            and all(a[k] == b[k] for k in prior.META_KEYS),
            "Model replay changed",
        )
        if profile == BASE:
            ev.sha(row["assistant"])
        else:
            validate(row["values"], a, b)
            out.append(row["values"] | {"n": a["answers"]})
    return out


def metrics(t):
    n = t["n"]
    return {
        "agreement": t["top1"] / n,
        "kl": t["kl"] / n,
        "reverse_kl": t["reverse_kl"] / n,
        "tv": t["tv"] / n,
        "ppl_ratio": math.exp((t["candidate_nll"] - t["base_nll"]) / n),
        "hit_delta": (t["candidate_wins"] - t["base_wins"]) / n,
    }


def aggregate(rows):
    t = {k: sum(r[k] for r in rows) for k in rows[0]}
    return {
        "sum": t,
        "mean": metrics(t),
        "base_hit": (t["base_wins"] + t["both_correct"]) / t["n"],
        "candidate_hit": (t["candidate_wins"] + t["both_correct"]) / t["n"],
        "fraction_changed": t["different_logits"] / (t["n"] * ev.V),
    }


def report(data):
    result = {}
    fields = (
        "n",
        "top1",
        "kl",
        "reverse_kl",
        "tv",
        "base_nll",
        "candidate_nll",
        "candidate_wins",
        "base_wins",
    )
    table = {}
    same = ("n", "base_nll", *BANDS)
    for name, rows in data.items():
        ev.check(
            len(rows) == 410 and sum(r["n"] for r in rows) == 201448, "Missing folds"
        )
        for r, a in zip(rows, data[PROFILES[1]], strict=True):
            ev.check(
                all(r[k] == a[k] for k in same)
                and r["both_correct"] + r["base_wins"]
                == a["both_correct"] + a["base_wins"],
                "Inconsistent stock reference",
            )
        result[name] = aggregate(rows)
        table[name] = [tuple(r[k] for k in fields) for r in rows]
    rng = random.Random(824)
    draws = {k: [] for k in result}
    for _ in range(prior.SAMPLES):
        indices = rng.choices(range(410), k=410)
        for k, vals in table.items():
            draws[k].append(
                metrics(
                    dict(
                        zip(
                            fields,
                            map(sum, zip(*(vals[i] for i in indices), strict=True)),
                            strict=True,
                        )
                    )
                )
            )
    for name, series in draws.items():
        result[name]["interval"] = {
            k: prior.quantiles([r[k] for r in series]) for k in series[0]
        }
    pairs = []
    for left, right in (
        ("ring-mid", "channel4"),
        ("ring-mid", "packed3"),
        ("packed2", "packed3"),
        ("channel4", "packed3"),
    ):
        pairs.append(
            {
                "base": left,
                "candidate": right,
                "delta": {
                    k: {
                        "mean": result[right]["mean"][k] - result[left]["mean"][k],
                        "interval": prior.quantiles(
                            [
                                b[k] - a[k]
                                for a, b in zip(draws[left], draws[right], strict=True)
                            ]
                        ),
                    }
                    for k in result[left]["mean"]
                },
            }
        )
    return {
        "n_logits": 201448 * ev.V,
        "draws": prior.SAMPLES,
        "models": result,
        "contrasts": pairs,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    p.add_argument("--inputs", type=Path, default=FOLDER.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = {k: [] for k in PROFILES[1:]}
    for fold in FOLDS:
        base = ev.read(filename(a.folder, BASE, fold))
        audit(base, a.inputs, BASE, fold, a.git, None)
        for k, rows in data.items():
            rows.extend(
                audit(
                    ev.read(filename(a.folder, k, fold)), a.inputs, k, fold, a.git, base
                )
            )
    summary = report(data)
    for k, row in summary["models"].items():
        print(k, row["mean"])
    f = a.folder / "summary.json"
    if a.write:
        f.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(f) == summary, "Local metrics changed")


if __name__ == "__main__":
    main()
