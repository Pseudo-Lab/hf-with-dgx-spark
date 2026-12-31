"""Recompute exact DeltaNet verification, partial accepts and end-to-end timings."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import compact_mtp_check as source
import evidence as ev
import retrieval_check
import search_check
import short_mixer_check as prior

OUT = ev.OUT.parent / "verify-window"
MODELS = prior.MODELS
WIDTHS = (*range(3, 9), 16)
SEED = 396
LAYERS = 30
BLOCKS = 6
ORDER = "ABBA"
SOURCES = prior.SOURCES | {"verify_window_check.py", "verify_window_run.py"}


def names(arm):
    # Six graphs of 3..8 rows and one 16-row graph, each warmed twice.
    return {} if arm == "A" else {"verify8": 540, "verify16": 90}


def control(panel, profile, refs, git):
    d = ev.read(panel / "short-mixer" / (profile + ".json"))
    prior.audit(d, profile, refs, prior.inputs(panel, refs[0], git), git)
    return d


def graphs(d):
    out = {}
    ev.check(d["isolated"].keys() == set(map(str, WIDTHS)), "Changed graph widths")
    for n, trial in d["isolated"].items():
        digest = trial["digests"]
        ev.check(
            digest.keys() == {"A", "B"}
            and digest["A"] == digest["B"]
            and len(digest["A"]) == 2,
            "Different output or FP32 update",
        )
        for value in digest["A"]:
            ev.sha(value)
        times = trial["us"]
        ev.check(
            times.keys() == {"A", "B"}
            and all(
                len(v) == 2 * BLOCKS and all(ev.finite(x) and x > 0 for x in v)
                for v in times.values()
            ),
            "Bad graph clocks",
        )
        a, b = (statistics.median(times[k]) for k in "AB")
        out[n] = {
            "base_us": a,
            "rust_us": b,
            "ratio": a / b,
            "faster": sum(x > y for x, y in zip(times["A"], times["B"], strict=True)),
        }
    return out


def widths(d):
    info = d["decisions"]
    ev.check(
        info.keys() == prior.CASES.keys() and ev.fingerprint(info) == d["schedule"],
        "Changed decisions",
    )
    used = Counter()
    partial = Counter()
    for rows in info.values():
        done = 1
        for drafted, checked, taken in rows:
            n = checked + 1
            ev.check(
                n in (2, *WIDTHS)
                and 0 <= taken <= checked
                and all(type(x) is int for x in (drafted, checked, taken)),
                "Invalid count",
            )
            used[str(n)] += 1
            if taken < checked:
                partial[str(n)] += 1
            done += taken + 1
        ev.check(done in (127, 128), "Missing verified positions")
    return {"dispatches": dict(used), "partial": dict(partial)}


def audit(d, profile, refs, old, git):
    ref, ctrl, _, sha = refs
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["control"] == ev.fingerprint(ctrl)
        and d["profile"] == profile
        and d["cache"] == sha
        and d["input_seed"] == SEED
        and d["proof"] == old["proof"]
        and d["schedule"] == old["schedule"]
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1,
        "Changed weights, token IDs, scores, logits, state or verification decisions",
    )
    return {"graphs": graphs(d), **widths(d), "model": answer(d, profile, ctrl)}


def answer(d, profile, ctrl):
    baseline = d["proof"]
    ev.check(baseline.keys() == prior.CASES.keys(), "Unexpected input set")
    cache = 0
    for key, n in prior.CASES.items():
        cache += prior.proof(baseline[key], n)
        if key in ("short", "code"):
            ev.check(
                baseline[key] == prior.mask(ctrl["traces"][key]),
                "Different classic traces",
            )
    samples = {"A": [], "B": []}
    sizes = {}
    result = []
    for arm, row in zip(ORDER, d["passes"], strict=True):
        ev.check(
            row["arm"] == arm
            and row["calls"] == names(arm)
            and row["proof"] == ev.fingerprint(baseline)
            and row["schedule"] == d["schedule"]
            and type(row["peak"]) is int
            and row["peak"] >= source.greedy_check.RESIDENT
            and row["settings"]
            == dict(source.settings(profile, "rust"), rust_short_mixer=False),
            "Wrong verification graph, schedule or model outputs",
        )
        ev.sha(row["schedule"])
        timed = row["timed"]
        order = list(prior.CASES) + list(reversed(prior.CASES))
        ev.check([e["case"] for e in timed] == order, "Missing or reordered timing")
        for rec in timed:
            prior.clock(rec, baseline[rec["case"]])
        samples[arm].extend(timed)
        result.append(prior.rates(timed))
        sizes[arm] = max(sizes.get(arm, 0), row["peak"])
    ev.check(len({row["schedule"] for row in d["passes"]}) == 1, "Changed decisions")
    totals = {k: prior.rates(v) for k, v in samples.items()}
    return {
        "times": totals,
        "change_pct": prior.compare(totals["A"], totals["B"]),
        "by_order_pct": [
            prior.compare(result[0], result[1]),
            prior.compare(result[3], result[2]),
        ],
        "positions": len(prior.CASES) * 128,
        "logits": len(prior.CASES) * 128 * ev.V,
        "cache": cache,
        "peak": sizes,
        "runs": result,
        "by_case": {
            case: {
                arm: prior.rates([r for r in items if r["case"] == case])
                for arm, items in samples.items()
            }
            for case in prior.CASES
        },
    }


def report(a):
    summary = {}
    for p in MODELS:
        d = ev.read(a.folder / (p + ".json"))
        refs = source.references(a, p)
        old = control(a.panel.parent, p, refs, a.git)
        summary[p] = audit(d, p, refs, old, a.git)
        print(p, summary[p]["model"]["change_pct"])
    dst = a.folder / "summary.json"
    raw = (
        json.dumps(
            summary, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
        )
        + "\n"
    )
    if a.write:
        dst.write_text(raw)
    ev.check(raw == dst.read_text(), "Stale verification summary")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source.q.args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    report(p.parse_args())
