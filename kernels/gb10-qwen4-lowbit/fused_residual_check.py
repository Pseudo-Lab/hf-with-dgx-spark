"""Audit fused residuals as an incremental change and in a complete stack."""

import argparse
import json
from pathlib import Path

import delta_scan_check as scans
import evidence as ev
import expert_rows_check as prior
import pipelined_qsa_check as qsa
import retrieval_check
import search_check

OUT = ev.OUT.parent / "fused-residual"
SOURCES = scans.SOURCES | {
    "fused_residual_run.py",
    "fused_residual_check.py",
    "pipelined_qsa_check.py",
    "attention_prefix_check.py",
}
PROMPTS = {"1025": (221000, None, None), **qsa.PROMPTS}
ORDER = "TABBATBATTAB"
MICRO = "ABBABAAB" * 2
LAYERS = (0, 79)
MEASURE = ("1025", "30713")
METRICS = {"first_ms": "first_ns", "wall_ms": "total_ns"}


def references(a, profile):
    refs, control = qsa.references(a, profile)
    # qsa.references already audited all lengths of delta-scan, including
    # 1025, and compared the lossless records to original Transformers.
    doc = ev.read(a.scan / (profile + ".json"))
    record = doc["cases"]["1025"]["runs"][0]
    sample = {"input": scans.INPUTS["1025"], "proof": record["proof"]}
    return refs, {"1025": sample, **control}


def sizes(n):
    return [n * 8192] * 2


def operator(n, data):
    ev.check(
        data["order"] == MICRO
        and data["elements"] == sizes(n)
        and set(data["operands"]) == {"x", "y", "f", "weight"}
        and data["exact"] == [True] * 2
        and all(type(x) is bool for x in data["exact"])
        and data["runs"] == {"residual_norm": MICRO.count("B")},
        "Changed intermediate checks or dispatch count",
    )
    for digest in data["operands"].values():
        ev.sha(digest)
    return scans.pairs(data["ms"], MICRO, 1)


def calls(arm, n):
    return {
        "scan": {"delta_scan": 30} if arm != "T" else {},
        "qsa": {"attend_prefetch": 10} if n > 2048 and arm != "T" else {},
        "fusion": {"fused_delta_prepare": 30} if arm != "T" else {},
        "join": {"residual_norm": 79, "consumed": 79} if arm == "B" else {},
    }


def comparison(records, base):
    ordered = [r for r in records if r["arm"] in (base, "B")]
    order = "".join(x["arm"] for x in ordered).replace(base, "A")
    return {
        label: scans.pairs([x[field] for x in ordered], order, 1e6)
        for label, field in METRICS.items()
    }


def trial(key, data, expected):
    n = int(key)
    layers = LAYERS if key in MEASURE else ()
    ev.check(
        data["input"] == expected["input"]
        and len(data["runs"]) == len(ORDER)
        and list(data["operators"]) == [str(layer) for layer in layers],
        "Wrong inputs, run count or layer count",
    )
    proof = expected["proof"]
    cache_size = prior.proof(proof, n)
    ops = data["operators"]
    if layers:
        ev.check(
            ops["0"]["operands"]["x"] != ops["79"]["operands"]["x"],
            "Repeated residual inputs",
        )
    metrics = {k: operator(n, v) for k, v in ops.items()}
    records = data["runs"]
    for arm, r in zip(ORDER, records, strict=True):
        prior.timing(r, key, "A", n)
        ev.check(
            r["arm"] == arm and r["calls"] == calls(arm, n) and r["proof"] == proof,
            "Changed GDN, QSA, IDs, logits, scores or state",
        )
    return {
        "increment": comparison(records, "A"),
        "stack": comparison(records, "T"),
        "peak": {a: max(x["peak"] for x in records if x["arm"] == a) for a in "TAB"},
        "operators": metrics,
        "cache": cache_size,
    }


def audit(d, refs, ctrl, profile, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["settings"] == prior.settings(profile)
        and d["steps"] == prior.STEPS
        and d["corpus"] == prior.CORPUS
        and d["model_cache"] == refs[3]
        and d["control"] == ev.fingerprint(ctrl)
        and list(d["cases"]) == list(PROMPTS)
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Different configuration, inputs, checkpoint or build",
    )
    results = {k: trial(k, v, ctrl[k]) for k, v in d["cases"].items()}
    out = {"by_length": results}
    for kind in ("increment", "stack"):
        table = {}
        for metric in METRICS:
            a, b = (
                sum(r[kind][metric]["sums"][i] for r in results.values())
                for i in range(2)
            )
            table[metric] = {
                "sums": [a, b],
                "ratio": a / b,
                "wins": sum(x[kind][metric]["wins"] for x in results.values()),
            }
        out[kind] = table
    return out


def args(p):
    qsa.args(p)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    outputs = {}
    build = None
    for profile in prior.PROFILES:
        d = ev.read(a.folder / (profile + ".json"))
        outputs[profile] = audit(d, *references(a, profile), profile, a.git)
        if not build:
            build = d["build"]
        ev.check(build == d["build"], "Different packages")
        print(profile, outputs[profile]["increment"], outputs[profile]["stack"])
    file = a.folder / "summary.json"
    s = json.dumps(outputs, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        file.write_text(s)
    ev.check(file.read_text() == s, "Stale residual timings")


if __name__ == "__main__":
    main()
