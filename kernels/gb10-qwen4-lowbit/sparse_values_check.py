"""Compare active value panels against dense PV on the same fused Qwen4 stack."""

import argparse
import json
from pathlib import Path

import delta_scan_check as scans
import evidence as ev
import expert_rows_check as prior
import pipelined_qsa_check as pipeline
import qsa_zero_check as zero
import retrieval_check
import search_check

OUT = ev.OUT.parent / "sparse-values"
SOURCES = zero.SOURCES | {"sparse_values_check.py", "sparse_values_run.py"}
PROMPTS = pipeline.PROMPTS
LAYERS = zero.LAYERS
ORDER = "ABBABAAB"
MICRO = pipeline.MICRO


def references(a, profile):
    refs, ctrl = pipeline.references(a, profile)
    data = ev.read(a.zero / (profile + ".json"))
    zero.audit(data, refs, ctrl, profile, a.git)
    for key, expected in ctrl.items():
        expected["sdpa"] = {
            str(x["layer"]): x["sdpa"] for x in data["cases"][key]["operators"]
        }
    return refs, ctrl


def calls(arm):
    ev.check(arm in ("A", "B"), "Unknown QSA variant")
    return {
        "scan": {"delta_scan": 30},
        "qsa": {("attend_sparse" if arm == "B" else "attend_prefetch"): 10},
        "fusion": {"fused_delta_prepare": 30},
        "join": {"residual_norm": 79, "consumed": 79},
    }


def panels(n, groups):
    # Row r (a 32-query CTA) visits key tiles through r // 4.
    # The packed extent consists of four such rows per 128-key tile.
    k = (n + 127) // 128
    tiles = 2 * k * (k + 1)
    interior = tiles - 4 * k - 4
    ev.check(
        len(groups) == 3 and all(type(x) is int for x in groups), "Bad vacancy counters"
    )
    all_tiles, empty, skipped = groups
    ev.check(
        all_tiles == tiles
        and 0 <= skipped <= interior
        and 4 * skipped <= empty <= tiles * 4,
        "Impossible masks",
    )
    return groups


def operator(n, data, expected):
    timing = pipeline.operator(n, data)
    ev.check(data["bits"]["sdpa"] == expected, "Changed full SDPA digest")
    return {"schedule": panels(n, data["panels"]), "timing": timing}


def trial(key, data, expected):
    n = int(key)
    ev.check(
        data["input"] == expected["input"]
        and len(data["runs"]) == len(ORDER)
        and list(data["operators"]) == [str(layer) for layer in LAYERS],
        "Wrong inputs, run count or layer count",
    )
    proof = expected["proof"]
    cache_size = prior.proof(proof, n)
    ops = data["operators"]
    ev.check(
        len({row["operands"]["query"] for row in ops.values()}) == len(LAYERS),
        "Repeated layer data",
    )
    metrics = {k: operator(n, row, expected["sdpa"][k]) for k, row in ops.items()}
    for arm, row in zip(ORDER, data["runs"], strict=True):
        prior.timing(row, key, "A", n)
        ev.check(
            row["arm"] == arm and row["calls"] == calls(arm) and row["proof"] == proof,
            "Changed dispatch, result or cache",
        )
    summary = {
        "panels": [sum(x["schedule"][j] for x in metrics.values()) for j in range(3)],
        "operators_ms": [sum(x["timing"][a] for x in metrics.values()) for a in "AB"],
        "peak": {
            a: max(x["peak"] for x in data["runs"] if x["arm"] == a) for a in "AB"
        },
        "cache": cache_size,
    }
    for label, field in (("first_ms", "first_ns"), ("wall_ms", "total_ns")):
        summary[label] = scans.pairs([x[field] for x in data["runs"]], ORDER, 1e6)
    return summary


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
    for metric in ("first_ms", "wall_ms"):
        a, b = (sum(r[metric]["sums"][j] for r in results.values()) for j in range(2))
        out[metric] = {
            "sums": [a, b],
            "ratio": a / b,
            "wins": sum(x[metric]["wins"] for x in results.values()),
        }
        long = [results[k][metric] for k in ("30713", "30720")]
        a, b = (sum(x["sums"][j] for x in long) for j in range(2))
        out["long_" + metric] = {
            "sums": [a, b],
            "ratio": a / b,
            "wins": sum(x["wins"] for x in long),
        }
    return out


def args(p):
    pipeline.args(p)
    p.add_argument("--zero", type=Path, default=zero.OUT)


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
        print(profile, outputs[profile]["first_ms"])
    file = a.folder / "summary.json"
    s = json.dumps(outputs, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        file.write_text(s)
    ev.check(file.read_text() == s, "Stale sparse value timings")


if __name__ == "__main__":
    main()
