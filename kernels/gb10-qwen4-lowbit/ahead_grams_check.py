"""Check fresh GB10 BF16 trials with long graphs and overlapping host reads."""

import argparse
import json
from pathlib import Path

import cycle_width_check as cycle
import evidence as ev
import gram_pages_check as pages
import graph_grams_check as legacy
import retrieval_check
import search_check

profiles = legacy.profiles
link = legacy.link
VISITS = legacy.VISITS
SOURCES = (
    legacy.SOURCES
    | cycle.sources(True)
    | {
        "ahead_grams_check.py",
        "cycle_width_run.py",
        *{
            "torch-ext/gb10_qwen4_lowbit/" + s + ".py"
            for s in (
                "early_grams",
                "mapped_grams",
                "gram_transfer",
                "target",
                "lexical",
                "ple",
                "stream",
            )
        },
    }
)
ORDER = ("off", "recent", "ahead", "ahead", "recent", "off")
ROOT = legacy.ROOT.parent / "ahead-grams"


def policy(mode):
    cfg = cycle.config("bf16", fixed=True)
    del cfg["order"]
    return cfg | {
        "graph_grams": None if mode == "off" else "recent",
        "ahead_grams": mode == "ahead",
        "prefetch_grams": False,
        "periodic": True,
    }


def verify_row(row, k, gold, ref, mode):
    n = gold["tokens"]
    ev.check(
        row["case"] == k
        and row["output"] == gold["output"]
        and row["cache"] == ev.fingerprint(gold["cache"]),
        "Changed timed BF16 output",
    )
    route = {key: row[key] for key in ("history", "cycles", "groups", "paired")}
    stats = cycle.dispatch(route, n, link.speed.bench.LENGTHS[k], 512, fixed=True)
    ev.check((stats["long"] > 0) == (k == "struct"), "Missing 512-position verifier")
    hints = None if mode == "off" else "recent"
    return link.speed.rates(row, n, k) | {
        "io": legacy.telemetry(row["io"], hints),
        "trace": ev.fingerprint(route),
        "long": stats["long"],
        "steps": stats["steps"],
    }


def audit(d, i, ref, git):
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    pages.private_files(d["before"], i)
    mode = ORDER[i]
    ev.check(
        d["reference"] == ref["verified"]
        and d["fixtures"] == ref["fixtures"]
        and d["target"] == ref["target"]
        and ev.fingerprint(d["config"]) == ev.fingerprint(policy(mode))
        and ev.fingerprint(d["proof"]) == ev.fingerprint(ref["proof"])
        and type(d["peak"]) is int
        and d["peak"] > 0,
        "Changed model, profile or exact traces",
    )
    ev.check(set(d["visits"]) == set(VISITS), "Expected both visits")
    result = {}
    for visit in VISITS:
        rows = d["visits"][visit]
        ev.check([r["case"] for r in rows] == list(link.CASES), "Changed request order")
        result[visit] = {
            k: verify_row(row, k, d["proof"][k], ref, mode)
            for row, k in zip(rows, link.CASES, strict=True)
        }
    cycle.preflight(d["preflight"], fixed=True)
    calls = d["ahead_calls"]
    ev.check(
        type(calls) is int and (calls >= 7 if mode == "ahead" else calls == 0),
        "Wrong graph stream dispatch",
    )
    if mode != "off":
        ev.check(
            sum(r["io"]["accepted"] for r in result["first"].values()) > 0,
            "No accepted page advice in first pass",
        )
    return result


def summary(rows, ref):
    ev.check(len(rows) == len(ORDER), "Incomplete paired workload")
    info = {}
    for k in link.CASES:
        traces = {w[visit][k]["trace"] for visit in VISITS for w in rows}
        ev.check(len(traces) == 1, "Different verification work")
    for visit in VISITS:
        info[visit] = {}
        for k in (*link.CASES, "all"):
            cases = link.CASES if k == "all" else (k,)
            n = sum(ref["proof"][j]["tokens"] for j in cases)
            times = [sum(w[visit][j]["ms"] for j in cases) for w in rows]
            majors = [sum(w[visit][j]["io"]["major"] for j in cases) for w in rows]
            by = {
                arm: [times[i] for i, v in enumerate(ORDER) if v == arm]
                for arm in ORDER
            }
            rates = {arm: 2000 * n / sum(t) for arm, t in by.items()}
            comparisons = {}
            for control, change in (
                ("off", "recent"),
                ("recent", "ahead"),
                ("off", "ahead"),
            ):
                comparisons[control + "_" + change] = {
                    "pooled": rates[change] / rates[control],
                    "pairs": [
                        x / y for x, y in zip(by[control], by[change], strict=True)
                    ],
                }
            info[visit][k] = {
                "tokens": n,
                "ms": times,
                "tps": rates,
                "major": majors,
                "ratios": comparisons,
            }
    return {"aggregate": info, "workers": rows}


def report(folder, inputs, git):
    ref = profiles.gold(inputs, "bf16")
    data = [ev.read(folder / f"{i}.json") for i in range(len(ORDER))]
    ev.check(
        all(
            d["build"] == data[0]["build"] and d["sources"] == data[0]["sources"]
            for d in data
        ),
        "Mixed builds",
    )
    return summary([audit(d, i, ref, git) for i, d in enumerate(data)], ref)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    p.add_argument("--inputs", type=Path, default=ROOT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = report(a.folder, a.inputs, a.git)
    raw = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Stale early n-gram summary")
    for visit, row in data["aggregate"].items():
        print(visit, row["all"])
