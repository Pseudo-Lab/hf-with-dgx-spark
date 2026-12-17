"""Compare FLA, an ordinary RMSNorm composition, and exact Qwen4 gates on paired answers."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import evidence as ev
import final_summary
import fla_check

sys.path.insert(0, str(ev.ROOT / "experiments/krew-oxide-gated"))
import quality_audit as gates

PAIRS = {"torch_fla": ("torch", "fla"), "ordinary_fla": ("ordinary", "fla")}
FILES = {"torch": "reference", "ordinary": "community-rs-ordinary", "fla": "hf-fla-v3"}


def histories(folder, rows):
    values = {}
    for k, name in FILES.items():
        items = ev.read(folder / (name + ".json"))
        ev.check(len(items) == len(rows[k]) == 450, "Missing answers")
        for ids, row in zip(items, rows[k], strict=True):
            ev.tokens(ids, row["length"])
            ev.check(
                hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                == row["output_sha256"],
                "Private output digest",
            )
        values[k] = items
    return {
        pair: [common(x, y) for x, y in zip(values[k], values[v], strict=True)]
        for pair, (k, v) in PAIRS.items()
    }


def common(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
        min(len(a), len(b)),
    )


def consistent(a, b):
    for left, right in zip(a, b, strict=True):
        ev.check(
            all(left[k] == right[k] for k in ("task", "subject", "row", "ids_sha256")),
            "Unpaired answers",
        )
        if left["output_sha256"] == right["output_sha256"]:
            ev.check(
                all(
                    left[k] == right[k]
                    for k in left
                    if k not in ("logits_sha256", "option_logits", "choice")
                ),
                "Changed grade for identical text",
            )


def overlap(rows):
    for key in ("ordinary", "fla"):
        consistent(rows["torch"], rows[key])

    def joint(base, x, y):
        a, b, c = (d["correct"] for d in (base, x, y))
        return ("w" if a else "l") + ("w" if b else "l") + ("w" if c else "l")

    results = {}
    for task in ("all", "kmmlu", "ko", "en"):
        triples = [
            v
            for v in zip(*(rows[k] for k in ("torch", "ordinary", "fla")), strict=True)
            if task == "all" or v[0]["task"] == task
        ]
        buckets = {
            k: 0 for k in ("www", "wwl", "wlw", "wll", "lww", "lwl", "llw", "lll")
        }
        for triple in triples:
            buckets[joint(*triple)] += 1
        results[task] = {
            "correct_patterns": buckets,
            "all_three_different_ids": sum(
                len({r["output_sha256"] for r in v}) == 3 for v in triples
            ),
            "all_three_identical_ids": sum(
                len({r["output_sha256"] for r in v}) == 1 for v in triples
            ),
        }
    return results


def assessment(rows, prefix):
    ev.check(set(PAIRS) == set(prefix), "Missing histories")
    result = {"common_prefix": prefix, "joint": overlap(rows)}
    for key, (a, b) in PAIRS.items():
        left, right = rows[a], rows[b]
        consistent(left, right)
        gates.prefixes(right, left, prefix[key])
        result[key] = {
            "overall": gates.describe(right, left, prefix[key]),
            "paired_accuracy": gates.interval(right, left),
            "other_grades": gates.sensitivity(right, left),
            "bilingual": ev.transitions(
                final_summary.bilingual(left), final_summary.bilingual(right)
            ),
        }
    return result


def report(a):
    ref, base = fla_check.prior(a.records, a.panel, a.git)
    trace = ev.read(a.folder / "trace.json")
    answers = ev.read(a.folder / "answers.json")
    fla_check.audit_trace(trace, ref, git=a.git)
    fla_check.audit_answers(answers, trace, ref, base, git=a.git)
    gates.audit(gates.probe.DEFAULT, a.git)
    torch = base["results"]
    ordered, ordinary = [
        ev.read(gates.probe.DEFAULT / (k + ".json"))["quality"]["results"]
        for k in gates.MODES
    ]
    ev.check(torch == ordered, "Mismatch with ordered Rust control")
    rows = {"torch": torch, "ordinary": ordinary, "fla": answers["results"]}
    path = a.folder / "outcomes.json"
    if a.private:
        prefix = histories(a.private, rows)
    else:
        ev.check(not a.write, "Private token histories required to write")
        prefix = ev.read(path)["common_prefix"]
    data = assessment(rows, prefix)
    data["control"] = {
        "torch": base["verified"],
        "ordinary": ev.fingerprint(ordinary),
        "fla": answers["verified"],
    }
    raw = (json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    if a.write:
        path.write_bytes(raw)
    ev.check(path.read_bytes() == raw, "Stale gate outcomes")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=fla_check.OUT)
    p.add_argument("--panel", type=Path, default=final_summary.DEST)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--private", type=Path)
    p.add_argument("--write", action="store_true")
    result = report(p.parse_args())
    print(json.dumps({k: result[k]["paired_accuracy"] for k in PAIRS}, indent=2))
