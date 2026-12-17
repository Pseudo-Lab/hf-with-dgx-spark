"""Recalculate serial Qwen4 prompt reuse timings and validate all three prefix gates."""

import argparse
import json
from pathlib import Path

import evidence as ev
import expert_rows_check as prior
import retrieval_check
import search_check

OUT = ev.OUT.parent / "attention-prefix"
SOURCES = prior.SOURCES | {"attention_prefix_run.py", "attention_prefix_check.py"}
ORDER = "ABCDDCBA"
CASES = prior.CASES[:5]
FAMILIES = ("8192-5000", "30720-5000", "30720-100000")
BUDGET = {"channel4": 22 << 30, "lossless-plus": 6 << 30}
QSA = tuple(range(3, 40, 4))
DELTA = tuple(i for i in range(40) if i not in QSA)


def cases(i):
    return CASES if i < 4 else (CASES[0], *reversed(CASES[1:]))


def layout(n, profile):
    m = (n + 127) // 128 * 128
    p = (n - 320) // 64 * 64
    qsa = 18432 * m + m * m // 32
    delta = 24896 * p + 32 * 128 * 128 * 4
    count = min(BUDGET[profile] // delta, 30)
    return m, p, qsa, delta, count


def references(a, profile):
    refs = prior.common.references(a, profile)
    ctrl = ev.read(a.experts / (profile + ".json"))
    prior.audit(ctrl, refs, profile, a.git)
    if profile == "lossless-plus":
        native = ev.read(a.experts / "reference.json")
        prior.original(native, refs, a.git)
        prior.compare_original(ctrl, native)
    return refs, ctrl


def counters(x, arm, n, profile, name):
    # QSA owns every 128-key tile it has read. DeltaNet's saved state
    # always ends at a complete 64-token boundary and keeps the tail live.
    m, p, qbytes, dbytes, count = layout(n, profile)
    t = n - 7 if name == "shorter" else n
    expected = 10 if arm in "CD" else 0
    ev.check(len(x["qsa"]) == expected, "Wrong QSA coverage")
    anchor = name == "anchor"
    for slot, z in zip(QSA[:expected], x["qsa"], strict=True):
        matched = z["rows"]
        ev.check(
            z["layer"] == slot
            and z["tokens"] == t
            and z["storage"] == qbytes
            and type(matched) is int
            and 0 <= matched <= t
            and (matched == t or matched % 128 == 0)
            and (not anchor or matched == 0),
            "Invalid QSA evidence",
        )
    entries = 30 if arm == "D" else 0
    ev.check(len(x["delta"]) == entries, "Wrong DeltaNet coverage")
    for i, (slot, z) in enumerate(zip(DELTA[:entries], x["delta"], strict=True)):
        enabled = i < count
        allowed = (
            ("budget",) if not enabled else ("save",) if anchor else ("hit", "changed")
        )
        ev.check(
            z["layer"] == slot
            and z["tokens"] == t
            and z["action"] in allowed
            and z["storage"] == (dbytes if enabled else 0)
            and z["rows"] == (p if z["action"] == "hit" else 0),
            "Changed checkpoint, memory cap or fallback",
        )
    ev.check(
        type(x["scans"]) is int
        and x["scans"] == 30 + (count if anchor and arm == "D" else 0),
        "Unexpected number of Rust scans",
    )
    ev.check(
        m >= t and sum(z["storage"] for z in x["delta"]) <= BUDGET[profile],
        "Exceeded budget",
    )


def measure(rows):
    ev.check(len(rows) == 2, "Missing mirror")
    for key in ("qsa", "delta", "scans", "reuse"):
        ev.check(rows[0][key] == rows[1][key], "Non-reproducible prefix hit")

    def avg(k):
        return sum(x[k] for x in rows) / 2e6

    return {
        "wall_ms": avg("total_ns"),
        "first_ms": avg("first_ns"),
        "peak": max(x["peak"] for x in rows),
        "qsa_rows": sum(x["rows"] for x in rows[0]["qsa"]),
        "delta_hits": sum(x["action"] == "hit" for x in rows[0]["delta"]),
        "expert_hits": rows[0]["reuse"]["hits"] if rows[0]["reuse"] else 0,
    }


def family(data, expected, key, profile):
    n = int(key.split("-")[0])
    ev.check(
        data["inputs"] == expected["inputs"]
        and ev.fingerprint(data["inputs"]) == prior.INPUTS[key],
        "Changed prompt",
    )
    by_name = {x["case"]: x["proof"] for x in expected["passes"][0]["records"]}
    groups = {k: {a: [] for a in "ABCD"} for k in CASES}
    totals = {a: [] for a in "ABCD"}
    for i, (trial, arm) in enumerate(zip(data["passes"], ORDER, strict=True)):
        ev.check(trial["arm"] == arm, "Changed crossover")
        edit = 0
        for name, row in zip(cases(i), trial["records"], strict=True):
            prior.timing(row, name, "A" if arm == "A" else "B", n)
            counters(row, arm, n, profile, name)
            ev.check(
                row["proof"] == by_name[name],
                "Different token, logits, score or final cache",
            )
            groups[name][arm].append(row)
            if name != "unrelated":
                edit += row["total_ns"]
        totals[arm].append(edit / 1e6)
    detail = {k: {a: measure(v) for a, v in ab.items()} for k, ab in groups.items()}
    for name in CASES:
        ev.check(
            all(
                groups[name][a][0]["reuse"] == groups[name]["B"][0]["reuse"]
                for a in "CD"
            )
            and groups[name]["C"][0]["qsa"] == groups[name]["D"][0]["qsa"],
            "Changed upstream gates",
        )
    _, _, qbytes, dbytes, count = layout(n, profile)
    qsa = qbytes * 10
    expert = prior.memory(n)
    storage = {
        "A": 0,
        "B": expert,
        "C": expert + qsa,
        "D": expert + qsa + dbytes * count,
    }
    edits = {a: sum(v) / 2 for a, v in totals.items()}
    peak = {a: max(x[a]["peak"] for x in detail.values()) for a in "ABCD"}
    ev.check(all(peak[a] >= storage[a] for a in "ABCD"), "Implausible memory")
    return {
        "cases": detail,
        "wall_ms": edits,
        "storage": storage,
        "peak": peak,
        "with_unrelated_ms": {
            a: v + detail["unrelated"][a]["wall_ms"] for a, v in edits.items()
        },
        "ratios": {a: edits["A"] / v for a, v in edits.items()},
        "paired": [x / y for x, y in zip(totals["A"], totals["D"], strict=True)],
        "tokens": len(CASES) * prior.STEPS,
        "logits": len(CASES) * prior.STEPS * ev.V,
    }


def audit(d, refs, ctrl, profile, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["settings"] == prior.settings(profile)
        and d["budget"] == BUDGET[profile]
        and d["steps"] == prior.STEPS
        and d["corpus"] == prior.CORPUS
        and d["model_cache"] == refs[3]
        and d["experts"] == ev.fingerprint(ctrl)
        and list(d["families"]) == list(FAMILIES)
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Wrong model, inputs or settings",
    )
    return {
        k: family(v, ctrl["families"][k], k, profile) for k, v in d["families"].items()
    }


def args(parser):
    prior.common.q.args(parser)
    parser.add_argument("--experts", type=Path, default=prior.OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    rows = {}
    builds = None
    for profile in prior.PROFILES:
        d = ev.read(a.folder / (profile + ".json"))
        rows[profile] = audit(d, *references(a, profile), profile, a.git)
        if builds is None:
            builds = d["build"]
        ev.check(d["build"] == builds, "Different packages")
        for k, row in rows[profile].items():
            print(profile, k, row["ratios"], row["paired"])
    dst = a.folder / "summary.json"
    raw = json.dumps(rows, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if a.write:
        dst.write_text(raw)
    ev.check(dst.read_text() == raw, "Stale attention-prefix summary")


if __name__ == "__main__":
    main()
