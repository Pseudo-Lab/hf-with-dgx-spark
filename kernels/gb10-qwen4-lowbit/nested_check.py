"""Audit nested routed weights, full-vocabulary decisions and actual holdout answers."""

import argparse
import json
from pathlib import Path

import budgets
import evidence as ev
import expert_serial_check as serial
import expert_widths as widths
import holdout
import progressive_check as prefix
import retrieval_check
import search_check

OUT = ev.OUT.parent / "nested"
MODES = {"wide2": 4, "p2": 2, "p4": 4, "p3": 3, "wide3": 4}
ORDER = list(MODES) + list(reversed(MODES))
# Six per KMMLU subject and four translations of the same math pairs per language.
INDICES = [i * 50 + j for i in range(5) for j in (0, 10, 20, 29, 39, 49)] + [
    x for i in (0, 33, 66, 99) for x in (250 + 2 * i, 251 + 2 * i)
]
SOURCES = prefix.SOURCES | {
    "nested_run.py",
    "nested_check.py",
    "many_run.py",
    "holdout.py",
    "grading.py",
    "expert_model_run.py",
    "wiki_trace.py",
    "dash_run.py",
    "expert_serial_check.py",
    "expert_widths.py",
    "budgets.py",
    "blend_plan.py",
}


def references(root, git):
    ref, _, channel, sha = serial.references(root, "channel4", git)
    base = ev.read(root / "holdout/reference.json")
    holdout.validate(base, base)
    fit = ev.read(root / "progressive/fit.json")
    prefix.fit.audit(fit)
    pilot = ev.read(root / "progressive-gpu/result.json")
    prefix.audit(pilot, root, git)
    return ref, base, channel, sha, fit["modes"]["joint"], pilot


def calls(tag):
    kind = {2: "prefix2", 3: "prefix3", 4: "p4"}[MODES[tag]]
    return [kind + "_up", kind + "_down"] * 40


def size(tag):
    bits = MODES[tag]
    return widths.FIXED + budgets.EXPERTS * bits // 8 + 80 * (64 if bits == 2 else 256)


def matrices(d, pilot):
    rows = d["matrices"]
    ev.check(len(rows) == 80, "Incomplete model")
    total = 0
    for j, x in enumerate(rows):
        i, side = j // 2, list(prefix.SHAPES)[j % 2]
        ev.check(x["layer"] == i and x["side"] == side, "Wrong model order")
        for k in ("input", "packed"):
            ev.sha(x[k])
            if i == prefix.LAYER:
                ev.check(x["panel"][k] == pilot["panels"][side][k], "Panel mismatch")
        for k in ("encode_ns", "tile_ns"):
            ev.check(prefix.positive(x[k]), "Invalid conversion time")
            total += x[k]
    ev.check(
        all(len({r[k] for r in rows}) == 80 for k in ("input", "packed"))
        and prefix.positive(d["prepare_ns"])
        and total < d["prepare_ns"],
        "Invalid times or duplicate weights",
    )
    return {
        "digest": ev.fingerprint([[x["input"], x["packed"]] for x in rows]),
        "encode_s": sum(r["encode_ns"] for r in rows) / 1e9,
        "tile_s": sum(r["tile_ns"] for r in rows) / 1e9,
        "prepare_s": d["prepare_ns"] / 1e9,
    }


def compare(rows, other):
    same = plus = minus = correct = base = 0
    for x in rows:
        a = x["result"]
        b = other["results"][x["index"]]
        same += a["output_sha256"] == b["output_sha256"]
        correct += a["correct"]
        base += b["correct"]
        plus += a["correct"] and not b["correct"]
        minus += b["correct"] and not a["correct"]
    return {
        "total": len(rows),
        "same_output": same,
        "correct": correct,
        "baseline": base,
        "gains": plus,
        "losses": minus,
    }


def quality(rows, indices, base, channel):
    ev.check([v["index"] for v in rows] == indices, "Unpaired questions")
    for row in rows:
        a = row["result"]
        idx = row["index"]
        b = base["results"][idx]
        ev.check(
            set(a) == set(b)
            and all(a[k] == b[k] for k in ("task", "subject", "row", "ids_sha256"))
            and type(a["correct"]) is bool
            and type(a["eos"]) is bool
            and type(a["length"]) is int
            and 0 < a["length"] <= holdout.LIMITS[a["task"]]
            and (a["eos"] or a["length"] == holdout.LIMITS[a["task"]]),
            "Unexpected task or stop",
        )
        for k in ("output_sha256", "logits_sha256"):
            ev.sha(a[k])
        for control in (b, channel["results"][idx]):
            ev.check(
                (
                    a["output_sha256"] != control["output_sha256"]
                    or a["correct"] == control["correct"]
                )
                and (a["logits_sha256"] != control["logits_sha256"] or a == control),
                "Conflicting scores",
            )
        if a["task"] == "kmmlu":
            ev.check(
                a["letter"] in ("A", "B", "C", "D", "other")
                and (not a["correct"] or a["letter"] != "other")
                and len(a["option_logits"]) == 4
                and all(ev.finite(v) for v in a["option_logits"])
                and all(type(a[k]) is bool for k in ("first", "choice")),
                "Invalid choice",
            )
        else:
            ev.check(
                all(type(a[k]) is bool for k in ("last_number", "tagged"))
                and (
                    not a["correct"] or (a["eos"] and a["tagged"] and a["last_number"])
                ),
                "Arithmetic grade",
            )
        n = row["prompt"] + a["length"] - 1
        ev.check(
            type(row["prompt"]) is int and 0 < row["prompt"] <= n <= 2048,
            "Bad cache length",
        )
        ev.cache_size(row["cache"], n)
    return {
        "tokens": sum(x["result"]["length"] for x in rows),
        "bf16": compare(rows, base),
        "channel4": compare(rows, channel),
        "tasks": {
            k: compare([x for x in rows if x["result"]["task"] == k], base)
            for k in holdout.LIMITS
        },
    }


def timing(runs, traces):
    ev.check(
        [list(x) for x in runs] == [["short", "code"], ["code", "short"]],
        "Changed timing order",
    )
    for run in runs:
        for name, t in run.items():
            ref = traces[name]
            ev.check(
                all(prefix.positive(t[k]) for k in ("first_ns", "decode_ns", "ns"))
                and t["decode_ns"] + t["first_ns"] <= t["ns"]
                and t["output"] == ev.fingerprint(ref["output"])
                and t["state"] == ev.fingerprint(ref["cache"]),
                "Wrong timed output or cache",
            )


def rates(rows):
    return {
        "all": 128e9 * len(rows) / sum(t["ns"] for t in rows),
        "decode": 127e9 * len(rows) / sum(t["decode_ns"] for t in rows),
        "first_ms": sum(t["first_ns"] for t in rows) / len(rows) / 1e6,
    }


def audit(d, refs, git):
    ref, base, channel, sha, anchor, pilot = refs
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["books"] == ev.fingerprint(anchor)
        and d["source"] == sha
        and d["panel"] == base["verified"]
        and d["inputs"] == holdout.INPUT_SHA
        and d["capacity"] == 2048
        and d["order"] == ORDER
        and [t["mode"] for t in d["passes"]] == ORDER
        and type(d["peak"]) is int
        and d["peak"] >= budgets.EXPERTS * 7 // 8 + widths.FIXED,
        "Wrong checkpoint, suite, order or memory",
    )
    summary = {
        "conversion": matrices(d, pilot),
        "peak": d["peak"],
        "quality": {},
        "timing": {},
    }
    first = {}
    for i, val in enumerate(d["passes"]):
        tag = val["mode"]
        logical = tag[-1]
        ev.check(
            val["target_bytes"] == size(tag)
            and val["calls"] == calls(tag)
            and val["inputs"] == {k: v[1] for k, v in ev.CASES.items()}
            and val["traces"].keys() == ev.CASES.keys()
            and ("answers" in val) == (i < len(MODES)),
            "Incomplete model or changed workload",
        )
        for name, stamp in val["traces"].items():
            ev.trace(stamp, name)
        timing(val["runs"], val["traces"])
        prior = first.setdefault(logical, val)
        ev.check(
            val["traces"] == prior["traces"]
            and val.get("answers", prior["answers"]) == prior["answers"],
            "Different decisions, logits or states for identical values",
        )
        if prior is val:
            summary["quality"][logical] = quality(
                val["answers"], INDICES, base, channel
            )
    for name in MODES:
        rounds = [x for x in d["passes"] if x["mode"] == name]
        rows = [m for p in rounds for m in p["runs"]]
        summary["timing"][name] = {
            "target_bytes": size(name),
            "bits": 8 * size(name) / budgets.PARAMETERS,
            "rates": rates([v for row in rows for v in row.values()]),
            "paired": [
                rates([v for r in p["runs"] for v in r.values()]) for p in rounds
            ],
            "cases": {k: rates([row[k] for row in rows]) for k in ev.CASES},
        }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    d = ev.read(a.folder / "result.json")
    s = audit(d, references(a.inputs, a.git), a.git)
    target = a.folder / "summary.json"
    if a.write:
        target.write_text(json.dumps(s, allow_nan=False, indent=2) + "\n")
    ev.check(ev.read(target) == s, "Changed summary")
    print("checked", len(s["timing"]), "complete Qwen4 configurations")


if __name__ == "__main__":
    main()
