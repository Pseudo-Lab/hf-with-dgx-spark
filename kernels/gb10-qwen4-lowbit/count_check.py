"""Offline audit of the 1024-position verifier and count-capped drafts."""

import argparse
import json
from pathlib import Path

import count_tasks as src
import cycle_width_check as c
import evidence as ev
import retrieval_check
import search_check

ROOT = c.ROOT.parent / "count-limits"
MODES = ("scalar", "native", "w3", "bf16")
BASE = {"bf16": "native", "w3": "scalar"}
ARMS = {"256": 256, "512": 512, "1024": 1024, "hint": 1024}
# Four first-order balanced rows, each arm present at each ordinal once.
ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
SOURCES = c.sources(True) | {
    "count_run.py",
    "count_check.py",
    "count_tasks.py",
    "src/ple_panel.rs",
    "record.py",
    "accuracy.py",
    "cycle_width_run.py",
    "basalt_speed_run.py",
    "context_run.py",
    "linked_prompts.py",
    *{
        "torch-ext/gb10_qwen4_lowbit/" + name
        for name in (
            "__init__.py",
            "stream.py",
            "target.py",
            "early_grams.py",
            "front.py",
            "gram_transfer.py",
            "ple_panel.py",
            "ple.py",
            "lexical.py",
            "rounding.py",
            "wide_suffix.py",
            "preflight.py",
            "draft.py",
        )
    },
}


def cases(mode):
    local = ("struct",) if mode == "bf16" else c.KEYS["w3"]
    return (*local, *src.TASKS)


def sequence(mode):
    names = tuple(ARMS)
    keys = cases(mode)
    return [
        (names[j], k)
        for i, row in enumerate(ORDER)
        for j in row
        for k in (keys if i % 2 == 0 else keys[::-1])
    ]


def limit(k):
    return src.SHAPES[k][2] if k in src.TASKS else c.w3.limit(k)


def family(mode):
    return "bf16" if mode in ("bf16", "native") else "w3"


def gold(inputs, mode):
    return c.gold(inputs, family(mode))


def anchor(inputs, mode, git):
    d = ev.read(inputs / "cycle-fixed" / (mode + ".json"))
    c.audit(d, gold(inputs, mode), mode, git, fixed=True)
    return d


def config(mode):
    cfg = c.config(family(mode), fixed=True)
    common = {"fresh": list(src.TASKS), "temperature": 0, "batch": 1, "thinking": False}
    if mode == "native":
        return common | {"profile": "transformers", "draft": None}
    if mode == "scalar":
        return (
            common
            | {k: cfg[k] for k in ("profile", "settings", "capacity")}
            | {"window": 0, "draft": None}
        )
    return (
        cfg
        | common
        | {
            "draft": cfg["draft"] | {"cycle_width": 1024, "compact_graphs": True},
            "cases": list(cases(mode)),
            "order": [list(r) for r in ORDER],
            "arms": ARMS,
            "ahead_grams": mode == "bf16",
            "graph_grams": "recent" if mode == "bf16" else None,
            "linked_ple": True,
        }
    )


def capture(d, mode):
    blocks = d["preflight"]
    ev.check(
        [r["width"] for r in blocks] == [32, 32, 64, 64, 128, 256, 512, 1024]
        and all(
            r["forwards"] == 3
            and r["commits"] == r["width"]
            and r["snapshot_bytes"] >= r["width"] * ev.V * 2
            and r["reference_steps"] == (1024 if i == 0 else 0)
            for i, r in enumerate(blocks)
        )
        and d["graphs"] == [*range(17), 32, 64, 128, 256, 512, 1024]
        and d["panels"] == 8
        and (d["ahead"] >= 8 if mode == "bf16" else d["ahead"] == 0),
        "Incomplete graph set or rollback proof",
    )


def expected(baseline, prior, mode):
    return {
        k: (baseline["controls"][k] if k in src.TASKS else prior["methods"]["512"][k])[
            "proof"
        ]
        for k in cases(mode)
    }


def dispatch(k, arm, route, n, size):
    width = ARMS[arm]
    sched = route["schedule"]
    stats = c.dispatch(sched, n, size, width, fixed=True, extended=True)
    hist = sched["history"]
    direct = [a + 1 for _, _, a, _ in hist[:-1] if a >= 16 and a & (a + 1)]
    ev.check(
        ev.fingerprint(direct) == ev.fingerprint(route["direct"]),
        "Changed shifted draft advance",
    )
    cuts = route["cuts"]
    ev.check(
        type(cuts) is list and (not cuts or (arm == "hint" and k != "words")),
        "Unrequested limit",
    )
    pos = 1
    potential = {}
    wasted = 0
    for j, (_, checked, take, _) in enumerate(hist):
        if j in sched["cycles"]:
            potential[pos] = checked + 1
        elif checked < 15:
            potential[pos] = None
        pos += take + 1
        wasted += checked - take
    prior = 0
    for edge, full, reduced in cuts:
        ev.check(
            all(type(v) is int for v in (edge, full, reduced))
            and edge in potential
            and prior < edge
            and full in (64, 128, 256, 512, 1024)
            and full <= min(width, limit(k) - edge)
            and reduced in (16, 32, 64, 128, 256, 512)
            and reduced < full
            and potential[edge] in (reduced, None),
            "Invalid cyclic cutoff",
        )
        prior = edge
    return stats | {"cuts": cuts, "wasted": wasted}


def proof(k, row):
    p = row["proof"]
    n = p["tokens"]
    ev.check(
        type(n) is int
        and 1 < n <= limit(k)
        and type(p["eos"]) is bool
        and (p["eos"] or n == limit(k)),
        "Short output without EOS",
    )
    ev.sha(p["output"])
    ev.sha(p["logits"])
    quality = src.grade(k, row["lines"])
    ev.check(
        ev.fingerprint(quality) == ev.fingerprint(row["quality"]), "Wrong line grade"
    )
    return ev.cache_size(p["cache"], src.INPUTS[k]["length"] + n - 1)


def audit(d, reference, mode, baseline, prior, git):
    retrieval_check.provenance(d, reference, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["mode"] == mode
        and d["reference"] == reference["verified"]
        and d["source"] == reference.get("source")
        and ev.fingerprint(d["manifest"]) == ev.fingerprint(src.INPUTS)
        and ev.fingerprint(d["config"]) == ev.fingerprint(config(mode))
        and d["baseline"] == (baseline and baseline["verified"])
        and d["prior"] == (prior and prior["verified"])
        and type(d["peak"]) is int
        and type(d["reserved"]) is int
        and 0 < d["peak"] <= d["reserved"],
        "Different input, measurement or build",
    )
    if mode not in BASE:
        ev.check(
            d["controls"].keys() == src.TASKS.keys()
            and not any(
                d[k]
                for k in ("paths", "graphs", "trials", "preflight", "panels", "ahead")
            ),
            "Missing scalar control or unexpected draft",
        )
        return {
            k: {
                "tokens": v["proof"]["tokens"],
                "cache": proof(k, v),
                "quality": v["quality"],
            }
            for k, v in d["controls"].items()
        }
    capture(d, mode)
    ev.check(d["controls"] == {} and d["paths"].keys() == ARMS.keys(), "Wrong arm set")
    want = expected(baseline, prior, mode)
    ev.check(
        [(r["arm"], r["case"]) for r in d["trials"]] == sequence(mode),
        "Unbalanced execution order",
    )
    results = {}
    for k, p in want.items():
        n = p["tokens"]
        size = src.INPUTS[k]["length"] if k in src.INPUTS else c.length(k)
        result = {
            "tokens": n,
            "fp32": n * ev.V,
            "cache": ev.cache_size(p["cache"], size + n - 1),
        }
        for arm in ARMS:
            routes = d["paths"][arm]
            ev.check(
                routes.keys() == want.keys()
                and ev.fingerprint(routes[k]["proof"]) == ev.fingerprint(p),
                "Different logits, ID, state or stop",
            )
            observed = {key: v for key, v in routes[k].items() if key != "proof"}
            stats = dispatch(k, arm, observed, n, size)
            if k not in src.TASKS and arm in ("256", "512"):
                ev.check(
                    observed["schedule"] == prior["methods"][arm][k]["trace"],
                    "Different earlier decision sequence",
                )
            timings = []
            for r in d["trials"]:
                if (r["case"], r["arm"]) == (k, arm):
                    ev.check(
                        r["output"] == p["output"]
                        and r["cache"] == ev.fingerprint(p["cache"])
                        and r["route"] == ev.fingerprint(observed),
                        "Inconsistent timed path or output",
                    )
                    timings.append(c.w3.timing(r, n))
            ms = sum(t["ms"] for t in timings) / len(timings)
            result[arm] = stats | {
                "ms": ms,
                "wall_tps": 1000 * n / ms,
                "samples": timings,
            }
        results[k] = result

    def total(keys):
        count = sum(results[k]["tokens"] for k in keys)
        ms = {arm: sum(results[k][arm]["ms"] for k in keys) for arm in ARMS}
        return {
            "tokens": count,
            "ms": ms,
            "wall_tps": {a: 1000 * count / v for a, v in ms.items()},
            "wasted": {a: sum(results[k][a]["wasted"] for k in keys) for a in ARMS},
            "fp32": sum(results[k]["fp32"] for k in keys),
            "cache": sum(results[k]["cache"] for k in keys),
        }

    return {
        "cases": results,
        "held_out": total(src.TASKS),
        "total": total(want),
        "peak": d["peak"],
        "reserved": d["reserved"],
    }


def report(folder, inputs, git):
    raw = {m: ev.read(folder / (m + ".json")) for m in MODES}
    summary = {}
    for mode, d in raw.items():
        ev.check(
            d["build"] == raw["scalar"]["build"]
            and d["sources"] == raw["scalar"]["sources"],
            "Mixed packages",
        )
        prior = anchor(inputs, mode, git) if mode in BASE else None
        summary[mode] = audit(
            d, gold(inputs, mode), mode, raw.get(BASE.get(mode)), prior, git
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    p.add_argument("--inputs", type=Path, default=ROOT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = report(a.folder, a.inputs, a.git)
    dst = a.folder / "summary.json"
    data = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        dst.write_text(data)
    ev.check(data == dst.read_text(), "Stale count result")
    for mode in BASE:
        print(mode, result[mode]["held_out"])
