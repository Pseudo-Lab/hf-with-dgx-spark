"""Check graph counts, eager draft coverage and exact work on the full model."""

import argparse
import json
from pathlib import Path

import cycle_width_check as c
import evidence as ev
import retrieval_check
import search_check

ROOT = c.ROOT.parent / "draft-capture"
ORDER = (False, True, True, False)
CASES = c.KEYS
SOURCES = c.sources(True) | {
    "draft_capture_run.py",
    "draft_capture_check.py",
    "cycle_width_run.py",
    "accuracy.py",
    "basalt_speed_run.py",
    "src/ple_panel.rs",
    "generate.py",
    *{
        "torch-ext/gb10_qwen4_lowbit/" + name
        for name in (
            "__init__.py",
            "draft.py",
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


def sources(commit):
    if not commit:
        return SOURCES
    return SOURCES | {
        "src/linked_commit.rs",
        "torch-ext/gb10_qwen4_lowbit/linked_commit.py",
        "torch-ext/gb10_qwen4_lowbit/preflight.py",
        "torch-ext/gb10_qwen4_lowbit/preflight_bits.py",
    }


def counts(d, enabled):
    entries = d["linked_captures"]
    ev.check(
        sorted(v["width"] for v in entries) == [32, 32, 64, 64, 128, 256, 512]
        and type(d["preflight_ns"]) is int
        and d["preflight_ns"] > 0,
        "Incomplete wide commit capture",
    )
    for record in entries:
        w = record["width"]
        ev.check(
            all(type(record[k]) is int for k in ("width", "back", "words"))
            and record["planned"] is enabled
            and record["back"] == (0 if enabled else w)
            and record["words"]
            == ((w // 16 * 30 * 3 + 31 + (w - 1) * 114) if enabled else 0)
            and type(record["capture_ns"]) is int
            and record["capture_ns"] > 0,
            "Different rollback graph or descriptor count",
        )
    elapsed = sum(v["capture_ns"] for v in entries)
    ev.check(
        elapsed + d["preflight_ns"] + d["draft_ns"] <= d["setup_ns"],
        "Overlapping capture intervals",
    )
    return {
        "plans": sum(v["planned"] for v in entries),
        "back": sum(v["back"] for v in entries),
        "descriptor_bytes": 8 * sum(v["words"] for v in entries),
        "capture_ns": elapsed,
        "preflight_ns": d["preflight_ns"],
    }


def options(mode, index, *, commit=False):
    spec = c.config(mode, fixed=True)
    return spec | {
        "cases": list(CASES[mode]),
        "order": list(ORDER),
        "passes": 3,
        "ahead_grams": mode == "bf16",
        "graph_grams": "recent" if mode == "bf16" else None,
        "linked_ple": True,
        "draft": spec["draft"] | {"compact_graphs": commit or ORDER[index]},
        **({"linked_commit": ORDER[index]} if commit else {}),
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
    linked = True
    wanted = (
        list(range(17)) + [32, 64, 128, 256, 512] if ORDER[index] else list(range(513))
    )
    ev.check(
        ev.fingerprint(d["graphs"]) == ev.fingerprint(wanted), "Unexpected draft graphs"
    )
    for key in (
        "draft_ns",
        "setup_ns",
        "reserved_before",
        "reserved_after",
        "ready_reserved",
        "ready_allocated",
    ):
        ev.check(type(d[key]) is int and d[key] > 0, "Bad clock or memory count")
    ev.check(
        d["setup_ns"] >= d["draft_ns"] and d["ready_reserved"] >= d["ready_allocated"],
        "Inconsistent memory or elapsed interval",
    )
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


def direct(trace):
    # A partial acceptance is consumed at the start of the NEXT MTP step.
    # A final single-token remainder does not call the draft again.
    return [v + 1 for _, _, v, _ in trace["history"][:-1] if v >= 16 and ((v + 1) & v)]


def agreement():
    lengths = [n for n in range(17, 513) if n & (n - 1)]
    # FP32 probability, i64 token, BF16 hidden, i64 edge, shifted K and V.
    return {
        "lengths": lengths,
        "bytes": sum(4 + 8 + 8192 * 2 + 8 + 2 * 2 * n * 256 * 2 for n in lengths),
    }


def coverage(d, mode, index):
    expected = {
        k: (direct(d["cases"][k]["trace"]) if ORDER[index] else []) for k in CASES[mode]
    }
    ev.check(
        ev.fingerprint(d["direct"]) == ev.fingerprint(expected),
        "Different direct lengths",
    )
    ev.check(
        ev.fingerprint(d["agreement"])
        == ev.fingerprint(None if ORDER[index] else agreement()),
        "Missing irregular length proof",
    )
    ev.check(
        type(d["reserved_peak"]) is int
        and d["reserved_peak"]
        >= max(
            d["ready_reserved"], d["peak"], d["reserved_before"], d["reserved_after"]
        ),
        "Inconsistent allocator high water mark",
    )


def audit(d, ref, mode, index, git, *, commit=False):
    retrieval_check.provenance(d, ref, sources(commit), git, builds=search_check.BUILDS)
    ev.check(
        d["mode"] == mode
        and type(d["index"]) is int
        and d["index"] == index
        and ev.fingerprint(d["config"])
        == ev.fingerprint(options(mode, index, commit=commit))
        and d["reference"] == ref["verified"]
        and d["source"] == ref["source"]
        and type(d["peak"]) is int
        and d["peak"] > 0,
        "Different weights, program or settings",
    )
    compact = 1 if commit else index
    validate_capture(d, mode, compact)
    coverage(d, mode, compact)
    if commit:
        counts(d, ORDER[index])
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


def report(folder, inputs, git, *, commit=False):
    a, b = ("graphs", "rust") if commit else ("full", "compact")
    summary = {}
    package = None
    for mode, keys in CASES.items():
        ref = anchor(inputs, mode, git)
        workers = []
        setup = []
        for i in range(len(ORDER)):
            d = ev.read(folder / f"{mode}-{i}.json")
            stamp = ev.fingerprint([d["sources"], d["build"]])
            if package is None:
                package = stamp
            ev.check(stamp == package, "Different software across workers")
            stats = audit(d, ref, mode, i, git, commit=commit)
            workers.append(stats)
            setup.append(
                {
                    "graphs": len(d["graphs"]),
                    **(counts(d, ORDER[i]) if commit else {}),
                    "direct": d["direct"],
                    "reserved_delta": d["reserved_after"] - d["reserved_before"],
                    **{
                        k: d[k]
                        for k in (
                            "draft_ns",
                            "setup_ns",
                            "ready_allocated",
                            "ready_reserved",
                            "peak",
                            "reserved_peak",
                        )
                    },
                }
            )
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
            for active, name in ((False, a), (True, b)):
                samples = [
                    r
                    for j, stats in enumerate(workers)
                    if ORDER[j] == active
                    for r in stats[k]
                ]
                ms = sum(r["ms"] for r in samples) / len(samples)
                cases[k][name] = {"ms": ms, "tps": n * 1000 / ms, "samples": samples}
            cases[k]["speedup"] = cases[k][a]["ms"] / cases[k][b]["ms"]
        n = sum(t["n"] for t in cases.values())
        ms = [sum(t["ms"] for key in keys for t in w[key]) / 3 for w in workers]
        by = {name: sum(t[name]["ms"] for t in cases.values()) for name in (a, b)}
        summary[mode] = {
            "setup": setup,
            "workers_ms": ms,
            "cases": cases,
            "total": {
                "tokens": n,
                "ms": by,
                "tps": {k: n * 1000 / m for k, m in by.items()},
                "order_pairs": [ms[0] / ms[1], ms[3] / ms[2]],
                "speedup": by[a] / by[b],
                "fp32": sum(t["fp32"] for t in cases.values()),
                "cache": sum(t["cache"] for t in cases.values()),
            },
        }
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--commit", action="store_true")
    p.add_argument("--inputs", type=Path, default=ROOT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        a.folder = ROOT.parent / "linked-commit" if a.commit else ROOT
    summary = report(a.folder, a.inputs, a.git, commit=a.commit)
    path = a.folder / "summary.json"
    s = json.dumps(summary, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if a.write:
        path.write_text(s)
    ev.check(s == path.read_text(), "Stale draft capture summary")
    for mode, row in summary.items():
        print(mode, row["total"])
