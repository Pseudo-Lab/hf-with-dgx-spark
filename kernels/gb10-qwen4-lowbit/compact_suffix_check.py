"""Audit ordinary-key and register-transposed QSA against native Qwen4 generation."""

import argparse
import json
from pathlib import Path

import evidence as ev
import linked_dense_check as dense
import long_answers_check as source
import retrieval_check
import search_check

OUT = source.OUT.parent / "compact-suffix"
SOURCES = (
    source.SOURCES
    | dense.SOURCES
    | {"compact_suffix_check.py", "compact_suffix_run.py"}
)
ARMS = ("ordinary", "compact")
WIDTHS = (*range(2, 9), 16, 32, 64, 128)
CASES = tuple(source.CASES)
MODE = "series128"
ORDER = source.ORDER
CAP = source.CAP


def policy():
    cfg = dense.dense.policy()
    return {
        k: cfg[k]
        for k in (
            "profile",
            "temperature",
            "capacity",
            "settings",
            "bits",
            "window",
            "draft",
        )
    } | {
        "mode": MODE,
        "linked": "head128",
        "paired": False,
        "prefill": "B",
        "order": ORDER,
        "arms": list(ARMS),
    }


def capture():
    # Capture the same warmups as the reference decoder. 32..128-row
    # blocks chain 16-row QSA calls on each of the ten attention layers.
    return {
        str(n): {"queries": min(n, 16), "capacity": CAP, "calls": 30 * max(n // 16, 1)}
        for n in WIDTHS
    }


def schedule():
    return [
        (ARMS[tag == "B"], k)
        for i, tag in enumerate(ORDER)
        for k in CASES[:: 1 if i % 2 == 0 else -1]
    ]


def result(k, record, gold):
    expected = source.expected(k, "B")
    ev.check(
        record["input"] == source.text.PINS[k] and set(record["proof"]) == set(ARMS),
        "Wrong prompts or missing reference",
    )
    trace = record["proof"]["ordinary"]["trace"]
    dense.speed.events(trace, MODE, gold["tokens"])
    target = {"output": gold, "calls": expected, "trace": trace}
    ev.check(
        all(
            ev.fingerprint(p) == ev.fingerprint(target)
            for p in record["proof"].values()
        ),
        "Changed logits, greedy generation, proposal schedule or final state",
    )
    return trace


def timing(rows, proof, traces):
    clocks = {k: [] for k in CASES}
    ev.check(len(rows) == len(schedule()), "Incomplete crossover")
    for (mode, k), row in zip(schedule(), rows, strict=True):
        ref = proof[k]
        ev.check(
            (row["mode"], row["case"]) == (mode, k)
            and row["output"] == ref["output"]
            and row["cache"] == ev.fingerprint(ref["cache"])
            and row["calls"] == source.expected(k, "B")
            and ev.fingerprint(row["trace"]) == ev.fingerprint(traces[k]),
            "Changed order, generation, prefill or trace",
        )
        f, l, t = [row[p + "_ns"] for p in ("first", "last", "total")]
        ev.check(
            all(type(v) is int for v in (f, l, t)) and 0 < f < l <= t, "Invalid clocks"
        )
        clocks[k].append({"first": f, "decode": l - f, "total": t})
    scores = {}
    for k, records in clocks.items():
        count = proof[k]["tokens"]
        work = traces[k]["widths"]
        panel = sum(v[0] * 10 * max(1, int(w) // 16) for w, v in work.items())
        launches = sum(v[0] * 10 * (int(w) // 2 + int(w) % 2) for w, v in work.items())
        entry = scores[k] = {
            "tokens": count,
            "qsa_calls": panel,
            "score_grids": launches,
        }
        for phase in ("first", "decode", "total"):
            vals = source.scan.pairs([r[phase] for r in records], ORDER, 1.0e6)
            if phase != "first":
                vals["tps"] = [
                    1000 * ORDER.count("A") * (count - (phase == "decode")) / s
                    for s in vals["sums"]
                ]
            entry[phase] = vals
    return {"cases": scores, "all": source.aggregate(scores)}


def audit(data, refs, git):
    base, native = refs
    retrieval_check.provenance(data, base, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        data["capture"] == capture()
        and data["config"] == policy()
        and data["traces"] == ev.fingerprint(base["traces"])
        and data["native"] == {k: v["verified"] for k, v in native.items()}
        and tuple(data["cases"]) == CASES
        and type(data["peak"]) is int
        and 0 < data["peak"] < 96 * 2**30
        and len({v["kernel"]["commit"] for v in data["build"].values()}) == 1,
        "Wrong full model, attention paths or validation suite",
    )
    gold = {k: source.outputs(native, k) for k in CASES}
    traces = {k: result(k, data["cases"][k], gold[k]) for k in CASES}
    tokens = sum(p["tokens"] for p in gold.values())
    cache = sum(
        ev.cache_size(p["cache"], source.text.PINS[k]["length"] + p["tokens"] - 1)
        for k, p in gold.items()
    )
    return {"tokens": tokens, "logits": tokens * ev.V, "cache": cache} | timing(
        data["runs"], gold, traces
    )


def args(p):
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--ranked", type=Path, default=source.old.OUT)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    summary = audit(ev.read(a.folder / "measure.json"), source.control(a), a.git)
    dst = a.folder / "summary.json"
    if a.write:
        with dst.open("x") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
    ev.check(ev.read(dst) == summary, "Changed crossover summary")
    print(summary["all"])
