"""Check full-model graph projection timings against the fixed-width evidence."""

import argparse
import json
from pathlib import Path

import cycle_width_check as c
import evidence as ev
import retrieval_check
import search_check

ROOT = c.ROOT.parent / "linked-ple"
ORDER = (False, True, True, False)
# Only these prompts actually switch to 32-512-position linked graphs.
CASES = {"bf16": ("struct",), "w3": c.KEYS["w3"]}
SOURCES = c.sources(True) | {
    "linked_ple_run.py",
    "linked_ple_check.py",
    "src/ple_panel.rs",
    "generate.py",
    *{
        "torch-ext/gb10_qwen4_lowbit/" + name
        for name in (
            "__init__.py",
            "front.py",
            "stream.py",
            "target.py",
            "early_grams.py",
            "ple_panel.py",
            "gram_transfer.py",
            "ple.py",
            "lexical.py",
            "rounding.py",
        )
    },
}


def options(mode, index):
    spec = c.config(mode, fixed=True)
    return spec | {
        "cases": list(CASES[mode]),
        "order": list(ORDER),
        "passes": 3,
        "ahead_grams": mode == "bf16",
        "graph_grams": "recent" if mode == "bf16" else None,
        "linked_ple": ORDER[index],
    }


def sequence(mode, index):
    cases = list(CASES[mode])
    return [k for i in range(3) for k in (cases[::-1] if (i + index) % 2 else cases)]


def anchor(inputs, mode, git):
    src = ev.read(inputs / "cycle-fixed" / (mode + ".json"))
    c.audit(src, c.gold(inputs, mode), mode, git, fixed=True)
    return src


def validate_capture(d, mode, index):
    n = d["panel_calls"]
    linked = ORDER[index]
    ev.check(
        type(n) is int
        and n == (7 if linked else 0)
        and type(d["bytes"]) is int
        and d["bytes"] == 41943040 * int(linked)
        and type(d["ahead_calls"]) is int
        and (d["ahead_calls"] >= 7 if mode == "bf16" else d["ahead_calls"] == 0),
        "Missing linked PLE projection or different gram staging",
    )
    c.preflight(d["preflight"], fixed=True)


def audit(d, ref, mode, index, git):
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["mode"] == mode
        and type(d["index"]) is int
        and d["index"] == index
        and ev.fingerprint(d["config"]) == ev.fingerprint(options(mode, index))
        and d["reference"] == ref["verified"]
        and d["source"] == ref["source"]
        and type(d["peak"]) is int
        and d["peak"] > 0,
        "Different weights, program or settings",
    )
    validate_capture(d, mode, index)
    work = {k: ref["methods"]["512"][k] for k in CASES[mode]}
    ev.check(
        ev.fingerprint(d["cases"]) == ev.fingerprint(work),
        "Changed outputs, cache, routing or logits",
    )
    ev.check(
        [t["case"] for t in d["trials"]] == sequence(mode, index),
        "Different measurement schedule",
    )
    results = {}
    for k, v in work.items():
        p = v["proof"]
        timings = []
        for row in d["trials"]:
            if row["case"] == k:
                ev.check(
                    row["output"] == p["output"]
                    and row["cache"] == ev.fingerprint(p["cache"])
                    and row["trace"] == ev.fingerprint(v["trace"]),
                    "Changed timed work",
                )
                timings.append(c.w3.timing(row, p["tokens"]))
        results[k] = timings
    return results


def report(folder, inputs, git):
    summary = {}
    package = None
    for mode, keys in CASES.items():
        ref = anchor(inputs, mode, git)
        workers = []
        for i in range(len(ORDER)):
            d = ev.read(folder / f"{mode}-{i}.json")
            stamp = ev.fingerprint([d["sources"], d["build"]])
            if package is None:
                package = stamp
            ev.check(stamp == package, "Different software across workers")
            stats = audit(d, ref, mode, i, git)
            workers.append(stats)
        cases = {}
        for k in keys:
            p = ref["methods"]["512"][k]["proof"]
            n = p["tokens"]
            cases[k] = {
                "n": n,
                "cache": ev.cache_size(p["cache"], c.length(k) + n - 1),
                "fp32": n * ev.V,
                "blocks": sum(
                    int(entry[1] >= 31)
                    for entry in ref["methods"]["512"][k]["trace"]["history"]
                ),
            }
            for active, name in ((False, "split"), (True, "linked")):
                samples = [
                    r
                    for j, stats in enumerate(workers)
                    if ORDER[j] == active
                    for r in stats[k]
                ]
                ms = sum(r["ms"] for r in samples) / len(samples)
                cases[k][name] = {"ms": ms, "tps": n * 1000 / ms, "samples": samples}
            cases[k]["speedup"] = cases[k]["split"]["ms"] / cases[k]["linked"]["ms"]
        n = sum(t["n"] for t in cases.values())
        ms = [sum(t["ms"] for key in keys for t in w[key]) / 3 for w in workers]
        by = {
            name: sum(t[name]["ms"] for t in cases.values())
            for name in ("split", "linked")
        }
        summary[mode] = {
            "workers_ms": ms,
            "cases": cases,
            "total": {
                "tokens": n,
                "ms": by,
                "tps": {k: n * 1000 / m for k, m in by.items()},
                "order_pairs": [ms[0] / ms[1], ms[3] / ms[2]],
                "speedup": by["split"] / by["linked"],
                "fp32": sum(t["fp32"] for t in cases.values()),
                "cache": sum(t["cache"] for t in cases.values()),
            },
        }
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    p.add_argument("--inputs", type=Path, default=ROOT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    summary = report(a.folder, a.inputs, a.git)
    path = a.folder / "summary.json"
    s = json.dumps(summary, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if a.write:
        path.write_text(s)
    ev.check(s == path.read_text(), "Stale linked PLE summary")
    for mode, row in summary.items():
        print(mode, row["total"])
