"""Check exact outputs and every dispatch for the extended periodic verifier."""

import argparse
import json
from pathlib import Path

import evidence as ev
import linked_dense_check as bf
import linked_int8_check as w3
import retrieval_check
import search_check
import spark_profile_check as profiles

ROOT = bf.ROOT.parent / "cycle-width"
KEYS = {"bf16": tuple(bf.CASES), "w3": ("struct", *w3.INPUTS)}
SOURCES = (
    bf.SOURCES
    | w3.sources("rows")
    | {
        "spark_profile.py",
        "spark_profile_check.py",
        "cycle_width_check.py",
        "cycle_width_run.py",
        "src/routes.rs",
        *{
            "torch-ext/gb10_qwen4_lowbit/" + name
            for name in ("draft.py", "wide_suffix.py", "exponent.py", "device.ptx")
        },
    }
)
ORDER = (128, 256, 256, 128, 256, 128, 128, 256)


def config(mode):
    base = bf.policy() if mode == "bf16" else w3.baseline.policy()
    base["draft"] = base["draft"] | {"cycle_width": 256, "attn_tile": 32}
    return {
        k: base[k]
        for k in (
            "profile",
            "capacity",
            "bits",
            "draft",
            "window",
            "settings",
            "temperature",
        )
    } | {
        "order": list(ORDER),
        "rows": "fused",
        "linked_shared": True,
        "qsa_bands": [2560, 5632, 9216],
        "reuse_preflight": True,
        "cases": list(KEYS[mode]),
        "graph_grams": None,
        "linked_experts": "column" if mode == "w3" else None,
    }


def gold(inputs, mode):
    return profiles.gold(inputs, "w3-shared" if mode == "w3" else "bf16")


def length(k):
    if k in w3.INPUTS:
        return w3.INPUTS[k]["length"]
    return bf.speed.bench.LENGTHS[k]


def preflight(records):
    expected = [32] * 2 + [64] * 2 + [128] * 4 + [256] * 4
    ev.check(
        [x["width"] for x in records] == expected
        and all(
            x["width"] == x["commits"]
            and x["forwards"] == 3
            and type(x["snapshot_bytes"]) is int
            and x["snapshot_bytes"] >= x["width"] * ev.V * 2
            for x in records
        ),
        "Incomplete preflight",
    )


def dispatch(sched, n, start, limit):
    """Rebuild QSA groups at the proposed end, then advance by accepted length only."""
    hist, cycles = sched["history"], sched["cycles"]
    ev.check(
        limit in (128, 256)
        and type(hist) is list
        and type(cycles) is list
        and all(type(i) is int and 0 <= i < len(hist) for i in cycles)
        and cycles == sorted(set(cycles)),
        "Bad cyclic indices",
    )
    pos = start
    counts = {}
    paired = []
    groups = []
    long = 0
    for i, row in enumerate(hist):
        proposed, checked, take, copied = row
        w = checked + 1
        ev.check(
            all(type(x) is int for x in row)
            and w in (*range(2, 9), 16, 32, 64, 128, 256)
            and w <= limit
            and 0 <= take <= checked <= proposed
            and 0 <= copied < checked
            and (w < 16 or (checked == proposed and copied == checked - 1))
            and (i not in cycles or w >= 16)
            and (w < 256 or i in cycles),
            "Invalid draft or commitment",
        )
        if w >= 32:
            end = pos + w
            if w >= 128:
                choice = (
                    16 if end <= 2560 else 8 if end <= 5632 else 4 if end <= 9216 else 2
                )
                groups.append([i, pos, choice])
            else:
                choice = 16 if end <= 6144 else 2
            if choice == 16:
                paired.append(i)
        c = counts.setdefault(str(w), [0, 0])
        c[0] += 1
        c[1] += take + 1
        pos += take + 1
        long += int(w == 256)
    ev.check(
        pos - start in (n - 1, n - 2)
        and ev.fingerprint(sched["groups"]) == ev.fingerprint(groups)
        and ev.fingerprint(sched["paired"]) == ev.fingerprint(paired),
        "Wrong QSA plan or endpoint",
    )
    return {
        "widths": counts,
        "steps": len(hist),
        "long": long,
        "cycles": len(cycles),
        "groups": {str(k): sum(v[2] == k for v in groups) for k in (16, 8, 4, 2)},
    }


def baseline(ref, mode, k):
    return (
        ref["route"][k]
        if mode == "bf16"
        else ref["methods"]["shared"]["events"][k]["route"]
    )


def sequence(mode):
    # Cross both method order and task order in two opposite four-pass blocks.
    return [
        (limit, k)
        for j, limit in enumerate(ORDER)
        for k in (KEYS[mode] if j % 4 < 2 else KEYS[mode][::-1])
    ]


def audit(d, ref, mode, git):
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["reference"] == ref["verified"]
        and d["source"] == ref.get("source")
        and d["mode"] == mode
        and ev.fingerprint(d["config"]) == ev.fingerprint(config(mode))
        and type(d["peak"]) is int
        and d["peak"] > 0,
        "Different target or execution settings",
    )
    preflight(d["preflight"])
    ev.check(
        set(d["methods"]) == {"128", "256"}
        and [(r["limit"], r["case"]) for r in d["trials"]] == sequence(mode),
        "Different experiment order",
    )
    summary = {}
    for limit in (128, 256):
        items = d["methods"][str(limit)]
        ev.check(set(items) == set(KEYS[mode]), "Different workloads")
        for k in KEYS[mode]:
            gold = ref["proof"][k]
            n = gold["tokens"]
            m = items[k]
            ev.check(
                ev.fingerprint(m["proof"]) == ev.fingerprint(gold),
                "Changed output, logits or cache on " + k,
            )
            trace = m["trace"]
            stats = dispatch(trace, n, length(k), limit)
            if limit == 128 or k in ("conv", "prose"):
                old = baseline(ref, mode, k)
                for key in ("history", "cycles"):
                    ev.check(
                        ev.fingerprint(trace[key]) == ev.fingerprint(old[key]),
                        "Changed original draft path",
                    )
            if k == "struct" and limit == 256:
                ev.check(stats["long"] > 0, "No 256-row verification")
            rows = [r for r in d["trials"] if (r["limit"], r["case"]) == (limit, k)]
            for r in rows:
                ev.check(
                    r["output"] == gold["output"]
                    and r["cache"] == ev.fingerprint(gold["cache"])
                    and r["trace"] == ev.fingerprint(trace),
                    "Changed timed work",
                )
            times = [w3.timing(r, n) for r in rows]
            total = sum(t["ms"] for t in times)
            work = summary.setdefault(
                k,
                {
                    "tokens": n,
                    "fp32": n * ev.V,
                    "cache": ev.cache_size(gold["cache"], length(k) + n - 1),
                },
            )
            work[str(limit)] = stats | {
                "runs": times,
                "wall_tps": 1000 * n * len(times) / total,
                "ms": total / len(times),
            }
    for value in summary.values():
        a, b = value["128"], value["256"]
        value["speedup"] = a["ms"] / b["ms"]
        value["pairs"] = [
            x["ms"] / y["ms"] for x, y in zip(a["runs"], b["runs"], strict=True)
        ]
    total = {
        key: sum(row[key] for row in summary.values())
        for key in ("tokens", "fp32", "cache")
    }
    by = {w: sum(row[w]["ms"] for row in summary.values()) for w in ("128", "256")}
    return {
        "total": total | {"ms": by, "speedup": by["128"] / by["256"]},
        "cases": summary,
    }


def report(folder, inputs, git):
    data = {m: ev.read(folder / (m + ".json")) for m in KEYS}
    for key in ("build", "sources"):
        ev.check(data["bf16"][key] == data["w3"][key], "Mixed packages")
    return {mode: audit(d, gold(inputs, mode), mode, git) for mode, d in data.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    p.add_argument("--inputs", type=Path, default=ROOT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = report(a.folder, a.inputs, a.git)
    path = a.folder / "summary.json"
    s = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        path.write_text(s)
    ev.check(s == path.read_text(), "Stale cycle width summary")
    for k, v in data.items():
        print(k, v["total"])
