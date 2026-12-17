"""Validate same-history predictions separately from free generation (CPU only)."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import mean, median

import evidence as ev
import final_summary
import fla_check
import fla_package
import retrieval_check
import search_check

SOURCES = fla_check.SOURCES | {"fla_replay.py", "fla_replay_check.py"}
VARIANTS = fla_check.ARMS + ("norm_only", "weight_only", "late")
PAIRS = {k: ("torch", k) for k in VARIANTS[1:]} | {"late_vs_fla": ("fla", "late")}
SCHEDULE = tuple(k for group in itertools.permutations(fla_check.ARMS) for k in group)
STEPS = 32


def compare(a, b, series):
    bits = series["bits"]
    n = fla_check.counts(bits, 128, ev.V)
    changed = [
        i
        for i, (x, y) in enumerate(zip(a["output"], b["output"], strict=True))
        if x != y
    ]
    ev.check(
        all(bits[i] for i in changed), "Prediction changed without logit differences"
    )
    ev.check((a["raw_sha256"] == b["raw_sha256"]) == (n == 0), "Logit digest")
    ev.check(set(series) == {"bits", "max_abs", "tv", "kl"}, "Unexpected metric")
    for k, low, high in [
        ("max_abs", 0, float("inf")),
        ("tv", 0, 1 + 1e-10),
        ("kl", -1e-10, float("inf")),
    ]:
        row = series[k]
        ev.check(
            len(row) == 128
            and all(
                ev.finite(x) and low <= x <= high and (bits[i] or x == 0)
                for i, x in enumerate(row)
            ),
            "Invalid probability or logit difference",
        )
    return {
        "changed_logits": n,
        "changed_steps": sum(x > 0 for x in bits),
        "changed_ids": changed,
        "max_abs": max(series["max_abs"]),
        "mean_tv": mean(series["tv"]),
        "max_tv": max(series["tv"]),
        "mean_kl": mean(series["kl"]),
        "changed_cache": sorted(
            k for k in a["cache"] if a["cache"][k] != b["cache"][k]
        ),
    }


def timings(rows, ref, actual):
    ev.check(tuple(row["arm"] for row in rows) == SCHEDULE, "Timing order")
    for row in rows:
        expected = actual if row["arm"] == "fla" else ref
        ev.check(row["ids"] == expected["output"][:STEPS], "Unstable greedy IDs")
        t, d, w = (row[k] for k in ("ttft_ms", "decode_tok_s", "total_ms"))
        ev.check(
            all(ev.finite(v) and v > 0 for v in (t, d, w))
            and t + (STEPS - 1) * 1000 / d <= w + 1e-6,
            "Invalid duration",
        )
    out = {}
    for arm in fla_check.ARMS:
        group = [row for row in rows if row["arm"] == arm]
        speed = [x["decode_tok_s"] for x in group]
        out[arm] = {
            "trials": len(group),
            "decode_tok_s": len(speed) / sum(1 / x for x in speed),
            "decode_range": [min(speed), max(speed)],
            "ttft_median_ms": median(x["ttft_ms"] for x in group),
            "wall_tok_s": 1000 * len(group) * STEPS / sum(x["total_ms"] for x in group),
        }
    return out


def case(item, key, ref, actual):
    ev.check(item["history"] == ref["output"], "Unmatched BF16 history")
    preds, dist = item["predictions"], item["distances"]
    ev.check(set(preds) == set(VARIANTS) and set(dist) == set(PAIRS), "Missing arm")
    for t in preds.values():
        ev.trace(t, key)
    ev.check(preds["torch"] == preds["krew"] == ref, "Forced BF16 trace")
    changes = {k: compare(preds[a], preds[b], dist[k]) for k, (a, b) in PAIRS.items()}
    for x, y, z in zip(
        *(dist[k]["bits"] for k in ("late", "fla", "late_vs_fla")), strict=True
    ):
        ev.check(abs(x - y) <= z <= x + y, "Inconsistent Hamming distances")
    orig = actual["trace"]
    m = next(
        (
            i + 1
            for i, (x, y) in enumerate(zip(ref["output"], orig["output"], strict=True))
            if x != y
        ),
        128,
    )
    ev.check(
        preds["fla"]["output"][:m] == orig["output"][:m]
        and dist["fla"]["bits"][:m] == actual["changed_logits"][:m],
        "Disagrees with free FLA prefix",
    )
    if m == 128:
        ev.check(preds["fla"] == orig, "Same history, different FLA trace")
    return {
        "matched_steps_of_free_generation": m,
        "forced": changes,
        "free": timings(item["free"], ref, orig),
    }


def audit(data, trace, ref, *, git):
    retrieval_check.provenance(data, ref, SOURCES, git, builds=search_check.BUILDS)
    fla_check.audit_trace(trace, ref, git=git)
    ev.check(
        data["pin"] == fla_package.PINS and data["control"] == trace["verified"],
        "Unpaired replay",
    )
    ev.check(data["cases"].keys() == ev.CASES.keys(), "Missing case")
    return {
        k: case(rec, k, ref["traces"][k], trace["cases"][k])
        for k, rec in data["cases"].items()
    }


def report(a):
    ref, _ = fla_check.prior(a.records, a.panel, a.git)
    result = audit(
        ev.read(a.folder / "replay.json"),
        ev.read(a.folder / "trace.json"),
        ref,
        git=a.git,
    )
    raw = (
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    path = a.folder / "replay-summary.json"
    if a.write:
        path.write_bytes(raw)
    ev.check(path.read_bytes() == raw, "Stale replay summary")
    print(raw.decode(), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=fla_check.OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--panel", type=Path, default=final_summary.DEST)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    report(p.parse_args())
