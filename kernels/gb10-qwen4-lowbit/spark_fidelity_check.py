"""Verify token-level BF16 and low-bit distribution shifts on the published corpus."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import evidence as ev
import expert_rows_check as ctrl
import retrieval_check
import search_check
import spark_receipts as s

OUT = s.DEST.parent / "spark-fidelity"
REF = "reference"
EXACT = "lossless-plus"
LOW = ("channel4", "ring-mid", "microscale")
PROFILES = (REF, EXACT, *LOW)
SKIP = 32
BLOCK = 128
FINGERPRINT = "756d9474b65c9971fa9dc31cd3bdb0f39e65e21b9dfd24f25fbd3933cea053d5"
SOURCES = ctrl.SOURCES | {
    "spark_receipts.py",
    "spark_fidelity_run.py",
    "spark_fidelity_check.py",
}
FIELDS = ("different", "agree", "true", "wins", "losses", "nll", "kl", "tv")


def inputs(tok, repo):
    data = s.asset(repo, "fidelity_corpus.json", s.CORPUS)
    ev.check(
        data["version"] == 2 and data["skip_tokens"] == SKIP, "Wrong prompt version"
    )
    meta = []
    tokens = []
    for item in [*data["short"], data["long_32k"]]:
        ids = tok.encode(item["text"], add_special_tokens=False)
        meta.append(
            {
                "id": item["id"],
                "category": item["category"],
                "tokens": len(ids),
                "digest": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            }
        )
        tokens.append(ids)
    return meta, tokens


def manifest(meta):
    ev.check(
        len(meta) == 47 and ev.fingerprint(meta) == FINGERPRINT, "Changed prompt tokens"
    )
    ev.check(
        sum(x["tokens"] - SKIP for x in meta[:-1]) == s.SHORT
        and meta[-1]["tokens"] == s.LONG + SKIP,
        "Changed denominator",
    )


def reference(a, name):
    return ctrl.common.references(a, EXACT if name == REF else name)


def settings(profile):
    ev.check(profile in PROFILES, "Unknown weights")
    if profile == REF:
        return {}
    return {
        "router": True,
        "capacity": 32768,
        "accelerated": True,
        "retain_prefill": True,
        "rust_delta": True,
        "rust_gate_kv": profile in (EXACT, "ring-mid"),
    }


def metrics(x, n, correct, *, exact):
    for key in ("different", "agree", "true", "wins", "losses"):
        ev.check(
            type(x[key]) is int
            and 0 <= x[key] <= (n * ev.V if key == "different" else n),
            "Invalid " + key,
        )
    ev.check(
        x["true"] - correct == x["wins"] - x["losses"]
        and x["losses"] <= correct
        and x["wins"] <= x["true"]
        and x["wins"] + x["losses"] <= n - x["agree"] <= x["different"],
        "Invalid top-one changes",
    )
    ev.check(
        all(ev.finite(x[k]) and x[k] >= 0 for k in ("kl", "nll", "tv"))
        and x["nll"] > 0
        and x["tv"] <= n
        and x["tv"] ** 2 <= 0.5 * n * x["kl"] + 1e-8,
        "Invalid distribution distance",
    )
    if exact:
        ev.check(
            x["different"] == x["kl"] == x["tv"] == 0 and x["agree"] == n,
            "Different BF16 distribution",
        )


def proof(row, length):
    ev.check(set(row) == {"cache", "hidden", "next"}, "Invalid prefill proof")
    for key in ("hidden", "next"):
        ev.sha(row[key])
    return ev.cache_size(row["cache"], length)


def audit(d, profile, refs, native, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    manifest(d["inputs"])
    ev.check(
        d["profile"] == profile
        and d["corpus"] == s.CORPUS
        and d["checkpoint"] == refs[3]
        and d["oracle"] == (None if profile == REF else native["verified"])
        and d["settings"] == settings(profile)
        and d["block"] == BLOCK
        and d["skip"] == SKIP
        and len(d["rows"]) == 47
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1,
        "Different run configuration",
    )
    exact = profile in (REF, EXACT)
    cache = 0
    for info, row, base in zip(d["inputs"], d["rows"], native["rows"], strict=True):
        n = info["tokens"]
        m = n - SKIP
        ev.check(
            row["id"] == base["id"] == info["id"]
            and row["count"] == base["count"] == m
            and row["elements"] == m * ev.V,
            "Incomplete document",
        )
        ev.sha(row["logits"])
        ev.check(
            row["reference_logits"] == base["logits"]
            and (row["logits"] == base["logits"]) == (row["different"] == 0),
            "Different source logits",
        )
        cache += proof(row["proof"], n)
        ev.check(
            type(row["peak"]) is int
            and row["peak"] > 0
            and type(row["prefill_ns"]) is int
            and row["prefill_ns"] > 0,
            "Missing GPU activity",
        )
        if profile in LOW:
            ev.check(
                row["proof"] == row["prior"] and row["prior_ns"] > 0,
                "Different same-weight prefill",
            )
        else:
            ev.check(
                row["prior"] is None
                and row["prior_ns"] is None
                and row["proof"] == base["proof"]
                and row["nll"] == base["nll"],
                "Different BF16 proof",
            )
        metrics(row, m, base["true"], exact=exact)
        if profile != REF:
            calls = row["calls"]
            ev.check(
                calls["scan"] == {"delta_scan": 30}
                and calls["delta"] == {"fused_delta_prepare": 30}
                and calls["join"] == {"residual_norm": 79, "consumed": 79}
                and calls["qsa"] == ({"attend_sparse": 10} if n > 2048 else {}),
                "Unexpected prefill dispatch",
            )
        else:
            ev.check(row["calls"] == {}, "Changed native model")
    return cache


def bootstrap(rows, baseline, reps=4000):
    """Paired document resampling. Each resample is still token weighted."""
    ev.check(
        len(rows) == len(baseline) == 46, "Only the short set has independent documents"
    )
    pairs = [
        (x["nll"] - y["nll"], x["count"]) for x, y in zip(rows, baseline, strict=True)
    ]
    rng = random.Random(439741)
    shifts = []
    for _ in range(reps):
        sample = rng.choices(pairs, k=len(pairs))
        shifts.append(math.fsum(d for d, n in sample) / sum(n for d, n in sample))
    shifts.sort()
    return [shifts[round(f * (reps - 1))] for f in (0.025, 0.975)]


def summary(rows, base):
    ev.check(
        len(rows) == len(base) > 0
        and all(
            a["id"] == b["id"] and a["count"] == b["count"]
            for a, b in zip(rows, base, strict=True)
        ),
        "Unpaired documents",
    )
    n = sum(x["count"] for x in rows)
    result = {k: sum(x[k] for x in rows) for k in FIELDS}
    average = math.fsum(x["nll"] for x in rows) / n
    shift = average - math.fsum(x["nll"] for x in base) / n
    return {
        **result,
        "count": n,
        "elements": ev.V * n,
        "mean_nll": average,
        "ppl": math.exp(average),
        "shift": shift,
        "relative": math.expm1(shift),
        "top1": result["true"] / n,
        "match": result["agree"] / n,
        "mean_kl": result["kl"] / n,
        "mean_tv": result["tv"] / n,
        "lower_nll": sum(a["nll"] < b["nll"] for a, b in zip(rows, base, strict=True)),
        "ci": bootstrap(rows, base) if len(rows) == 46 else None,
    }


def report(d, base):
    result = {}
    for name in ("short", "code", "prose", "long_code", "all"):
        idx = [
            i
            for i, x in enumerate(d["inputs"])
            if name == "all" or x["category"] == name or (name == "short" and i < 46)
        ]
        result[name] = summary(
            [d["rows"][i] for i in idx], [base["rows"][i] for i in idx]
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    ctrl.common.q.args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    base = ev.read(a.folder / "reference.json")
    table = {}
    for profile in PROFILES:
        d = ev.read(a.folder / (profile + ".json"))
        size = audit(d, profile, reference(a, profile), base, a.git)
        data = report(d, base)
        table[profile] = {
            "cache": size,
            "peak": max(row["peak"] for row in d["rows"]),
            **data,
        }
        print(
            profile,
            size,
            data["short"]["mean_nll"],
            data["long_code"]["mean_nll"],
            data["all"]["match"],
        )
    raw = s.pack(table)
    dest = a.folder / "summary.json"
    if a.write:
        dest.write_bytes(raw)
    ev.check(dest.read_bytes() == raw, "Different fidelity summary")


if __name__ == "__main__":
    main()
