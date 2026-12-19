"""Rebuild the HF FLA mapping comparison from paired Qwen4 traces on any CPU."""

import argparse
import json
from pathlib import Path
from statistics import median

import dash_check
import evidence as ev
import final_summary
import fla_package
import holdout
import retrieval_check
import search_check

OUT = ev.OUT.parent / "hf-fla"
SOURCES = (
    dash_check.SOURCES
    | final_summary.EXPERIMENT
    | {"final_summary.py", "fla_run.py", "fla_package.py", "fla_check.py"}
)
ARMS = ("torch", "fla", "krew")
ORDER = (ARMS + ARMS[::-1]) * 10
FIELDS = (
    "staged",
    "krew",
    "fla",
    "norm_only",
    "weight_only",
    "late",
    "late_vs_fla",
    "max_abs",
    "nonfinite",
)


def prior(records, panel, git):
    ref = ev.read(records / "reference.json")
    ev.validate(ref, ref)
    base = ev.read(panel / "reference.json")
    final_summary.audit(base, base, ref, git)
    return ref, base


def provenance(data, ref, git):
    retrieval_check.provenance(data, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(data["pin"] == fla_package.PINS, "Unexpected kernel pin")


def timing(rows):
    ev.check(
        tuple(key for key, _ in rows) == ORDER
        and all(ev.finite(t) and t > 0 for _, t in rows),
        "Missing or unordered gate measurement",
    )
    return {arm: median(t for key, t in rows if key == arm) / 30 for arm in ARMS}


def counts(values, size, limit):
    ev.check(
        len(values) == size and all(type(n) is int and 0 <= n <= limit for n in values),
        "Bad per-step count",
    )
    return sum(values)


def compare(item, key, control):
    n = ev.CASES[key][0]
    ev.check(
        item["calls"] == item["mapped"] == 30 * 128 and item["prompt"] == n,
        "Missing gate call",
    )
    total = item["totals"]
    width = 4096
    size = 30 * (n + 127) * width
    ev.check(set(total) == set(FIELDS), "Missing comparison")
    counts([total[k] for k in FIELDS if k != "max_abs"], len(FIELDS) - 1, size)
    ev.check(
        total["staged"] == total["krew"] == total["nonfinite"] == 0,
        "Failed bitwise control",
    )
    ev.check(ev.finite(total["max_abs"]) and total["max_abs"] >= 0, "Non-finite error")
    ev.check(
        abs(total["late"] - total["fla"])
        <= total["late_vs_fla"]
        <= total["fla"] + total["late"],
        "Inconsistent rounding distance",
    )
    ev.check(
        counts(item["changed_by_layer"], 30, (n + 127) * width)
        == total["fla"]
        == counts(item["changed_by_step"], 128, n * width * 30)
        and max(item["changed_by_step"][1:]) <= 30 * width,
        "Changed gate totals",
    )
    trace = item["trace"]
    ev.trace(trace, key)
    logits = item["changed_logits"]
    changes = counts(logits, 128, ev.V)
    ev.check(
        (changes == 0) == (trace["raw_sha256"] == control["raw_sha256"]),
        "Inconsistent logit digest",
    )
    different = [
        i
        for i, (x, y) in enumerate(zip(trace["output"], control["output"], strict=True))
        if x != y
    ]
    ev.check(
        all(logits[i] for i in different), "Same logits but different greedy choices"
    )
    # At the first divergent choice both models still saw identical input IDs.
    prefix = different[0] + 1 if different else 128
    a, b = item["timings"]
    return {
        "elements": size,
        **total,
        "prefill_us": timing(a),
        "decode_us": timing(b),
        "same_input_steps": prefix,
        "changed_logits_same_input": sum(logits[:prefix]),
        "changed_ids": len(different),
        "first_changed_id_zero_based": different[0] if different else None,
        "changed_cache": [
            k for k, v in trace["cache"].items() if control["cache"][k] != v
        ],
    }


def audit_trace(data, ref, *, git):
    provenance(data, ref, git)
    ev.check(
        data["control"] == ev.fingerprint(ref["traces"])
        and data["cases"].keys() == ev.CASES.keys(),
        "Unpaired gates",
    )
    return {k: compare(item, k, ref["traces"][k]) for k, item in data["cases"].items()}


def paired(a, b):
    return {
        **ev.transitions(a, b),
        "requests": len(a),
        "same_ids": sum(
            x["output_sha256"] == y["output_sha256"] for x, y in zip(a, b, strict=True)
        ),
        "same_logits": sum(
            x["logits_sha256"] == y["logits_sha256"] for x, y in zip(a, b, strict=True)
        ),
    }


def audit_answers(data, trace, ref, base, *, git):
    provenance(data, ref, git)
    ev.check(
        data["control"] == base["verified"]
        and data["trace"] == trace["verified"]
        and data["profile"] == "hf-fla-v3"
        and data["draft_bytes"] == 581592576,
        "Wrong decoder",
    )
    ev.check(
        data["traces"]
        == ev.fingerprint({k: v["trace"] for k, v in trace["cases"].items()}),
        "Divergent accelerated mapping",
    )
    ev.check(
        set(data["setup"]) == {"capture", "host"}
        and all(
            type(n) is int and n >= 30 and n % 30 == 0 for n in data["setup"].values()
        )
        and data["calls"] == {"host": 450 * 30},
        "Missing dynamic FLA calls",
    )
    holdout.validate(data, base)
    for x, y in zip(data["results"], base["results"], strict=True):
        ev.check(
            set(x) == set(y) and (x["logits_sha256"] != y["logits_sha256"] or x == y),
            "Unpaired answer",
        )
        if x["task"] == "kmmlu":
            ev.check(
                len(x["option_logits"]) == 4
                and all(ev.finite(s) for s in x["option_logits"])
                and x["letter"] in {"other", *list("ABCD")}
                and (not x["correct"] or x["letter"] != "other"),
                "Invalid option",
            )
            flags = ("first", "choice")
        else:
            flags = ("last_number", "tagged")
        ev.check(all(type(x[k]) is bool for k in flags), "Invalid grade")

    def rows(d, task):
        return [x for x in d["results"] if task == "all" or x["task"] == task]

    return {
        k: paired(rows(base, k), rows(data, k)) for k in ("all", "kmmlu", "ko", "en")
    }


def report(folder, records, panel, git, write, regrade=None):
    ref, base = prior(records, panel, git)
    trace = ev.read(folder / "trace.json")
    data = ev.read(folder / "answers.json")
    stats = audit_trace(trace, ref, git=git)
    answers = audit_answers(data, trace, ref, base, git=git)
    if regrade:
        final_summary.regrade(*regrade, data)
    raw = (
        json.dumps(
            {"gates": stats, "answers": answers},
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode()
    dst = folder / "summary.json"
    if write:
        dst.write_bytes(raw)
    ev.check(dst.read_bytes() == raw, "Stale FLA summary")
    return raw.decode()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--panel", type=Path, default=final_summary.DEST)
    p.add_argument("--regrade", nargs=2, type=Path, metavar=("CHECKPOINT", "PRIVATE"))
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    print(report(a.folder, a.records, a.panel, a.git, a.write, a.regrade), end="")
