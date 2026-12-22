"""Audit four short MTP policies against the pinned greedy target, without a GPU."""

import argparse
import json
import sys
from pathlib import Path

import basalt_fixtures as data
import cycle_width_check as cycle
import evidence as ev
import retrieval_check
import search_check
import spark_profile_check as spark
import summarize

sys.path.insert(0, str(ev.ROOT / "docs"))
import check_hf_wide as wide

ROOT = cycle.ROOT.parent / "leaf-policy"
ARMS = ("chain", "snapshot", "bank", "first")
STEMS = {"chain": (), "snapshot": (1, 2, 3), "bank": (1, 2, 3), "first": (1,)}
ORDER = "ABDCBCADCDBADACB"
MODES = ("w3-shared", "bf16")
CASES = ("conv", "prose")
MINIMUM = 0.14
SOURCES = (
    wide.SOURCES
    | cycle.sources(True)
    | {
        "leaf_policy_run.py",
        "leaf_policy_check.py",
        "torch-ext/gb10_qwen4_lowbit/leaves.py",
        "torch-ext/gb10_qwen4_lowbit/early_grams.py",
        "torch-ext/gb10_qwen4_lowbit/target.py",
        "torch-ext/gb10_qwen4_lowbit/lexical.py",
    }
)
FILES = (
    "docs/check_hf_wide.py",
    "kernels/gb10-qwen4-attention/src/verify.rs",
    "kernels/gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/window.py",
)


def order():
    for round_id in range(4):
        for k in CASES[:: 1 if round_id % 2 == 0 else -1]:
            for label in ORDER[4 * round_id : 4 * round_id + 4]:
                yield k, ARMS[ord(label) - 65]


def plan(record, n, arm, k):
    sched = record["trace"]
    stats = cycle.dispatch(sched, n, data.LENGTHS[k], 1024, fixed=True, extended=True)
    events = record["events"]
    history = sched["history"]
    prev = -1
    used = 0
    for e in events:
        index, stem, switch = e
        ev.check(
            type(index) is type(stem) is int
            and type(switch) is bool
            and prev < index < len(history)
            and stem in STEMS[arm],
            "Wrong branch",
        )
        prev = index
        drafted, checked, take, copied = history[index]
        ev.check(
            drafted == checked == stem
            and copied == 0
            and (not switch or take == checked),
            "Unexpected branch commitment",
        )
        used += int(switch)
    return {
        "steps": stats["steps"],
        "branches": len(events),
        "switches": used,
        "evaluated": sum(row[1] + 1 for row in history) + len(events),
    }


def verify_capture(c, mode):
    ev.check(mode in MODES, "Unknown leaf profile")
    ev.check(set(c) == {"snapshot", "bank"}, "Missing target graphs")
    for k, r in c.items():
        ev.check(
            r["widths"] == [3, 4, 5]
            and r["joint_ple"] == 3
            and r["early_grams"] == (3 if mode == "bf16" else 0)
            and len(r["stream_retries"]) == 3
            and all(type(v) is bool for v in r["stream_retries"])
            and (mode == "bf16" or not any(r["stream_retries"]))
            and r["buffered"] == [k == "bank"] * 3
            and r["draft_graphs"] == 23,
            "Different graph capture policy",
        )


def audit(d, inputs, mode, git):
    ref = spark.gold(inputs, mode)
    anchor = wide.anchor(inputs, mode)
    ev.check(
        d["mode"] == mode
        and d["source"] == ref.get("source")
        and d["fixtures"] == anchor["fixtures"]
        and d["reference"] == anchor["verified"]
        and d["command"] == wide.command(mode, "wide")
        and d["minimum"] == MINIMUM
        and d["stems"] == {k: list(s) for k, s in STEMS.items()},
        "Wrong recipe",
    )
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    sha = d["build"][ev.HERE.name]["kernel"]["commit"]
    ev.check(
        all(m["kernel"]["commit"] == sha for m in d["build"].values())
        and set(d["modules"]) == set(FILES),
        "Mixed kernel sources",
    )
    for name, digest in d["modules"].items():
        ev.sha(digest)
        if git:
            ev.check(
                summarize.historical(sha, ev.ROOT / name) == digest, "Changed source"
            )
    verify_capture(d["capture"], mode)
    ev.check(
        d["proof"] == {key: {k: anchor["proof"][k] for k in CASES} for key in ARMS}
        and set(d["paths"]) == set(CASES),
        "Missing score, output or cache proof",
    )
    counts = {}
    for k in CASES:
        paths = d["paths"][k]
        ev.check(
            set(paths) == set(ARMS) and paths["bank"] == paths["snapshot"],
            "Different rollback decisions",
        )
        counts[k] = {
            a: plan(paths[a], anchor["proof"][k]["tokens"], a, k) for a in ARMS
        }
    ev.check(
        type(d["peak"]) is int and 0 < d["peak"] <= d["reserved"] < 93 << 30,
        "Bad device peak",
    )
    times = {k: {a: [] for a in ARMS} for k in CASES}
    ev.check(len(d["timings"]) == len(tuple(order())), "Incomplete measurements")
    for (k, a), row in zip(order(), d["timings"], strict=True):
        ev.check(row["arm"] == a, "Unexpected run order")
        wide.rate(row, k, anchor["proof"][k], d["paths"][k][a])
        times[k][a].append(row["total_ns"])
    rates = {}
    for k in (*CASES, "all"):
        keys = (k,) if k != "all" else CASES
        rates[k] = {}
        n = sum(anchor["proof"][key]["tokens"] for key in keys)
        totals = {
            a: [sum(times[key][a][i] for key in keys) for i in range(4)] for a in ARMS
        }
        for a, t in totals.items():
            rates[k][a] = {
                "tps": n * 4e9 / sum(t),
                "faster": sum(x < y for x, y in zip(t, totals["chain"], strict=True)),
                "delta": sum(totals["chain"]) / sum(t) - 1,
            }
    n = sum(anchor["proof"][k]["tokens"] for k in CASES)
    return {
        "tokens": n,
        "logits": n * ev.V,
        "routes": counts,
        "rates": rates,
        "peak": d["peak"],
        "reserved": d["reserved"],
    }


def report(folder, inputs, git):
    baseline = None
    results = {}
    for mode in MODES:
        d = ev.read(folder / (mode + ".json"))
        results[mode] = audit(d, inputs, mode, git)
        common = [d[k] for k in ("build", "sources", "modules")]
        if baseline is None:
            baseline = common
        ev.check(baseline == common, "Multiple implementations")
    return {"modes": results, "revision": baseline[0][ev.HERE.name]["kernel"]["commit"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--inputs", type=Path, default=ROOT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = report(args.folder, args.inputs, args.git)
    dest = args.folder / "summary.json"
    if args.write:
        dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(dest) == result, "Changed sibling summary")
    print(result["revision"])
