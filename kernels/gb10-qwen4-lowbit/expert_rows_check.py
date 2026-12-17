"""Check full-model ABBA timing and exact cache/logit proofs for expert row reuse."""

import argparse
import json
from pathlib import Path

import compact_mtp_check as common
import evidence as ev
import retrieval_check
import search_check

OUT = ev.OUT.parent / "expert-rows"
PROFILES = ("channel4", "lossless-plus")
SOURCES = common.SOURCES | {
    "expert_rows_check.py",
    "expert_rows_run.py",
    "study.py",
    "accuracy.py",
    "record.py",
}
INPUTS = {
    "8192-5000": "5ef2135f9a1ec556f2fd7c37c685b968b149c34fe1f595329848537a6a455acc",
    "16384-5000": "e38c4fa8cbda91eccfa844ed9135b6aa8a56f24a6ae093cd76db692e1a091e58",
    "30720-5000": "00a94246c63f461bdf1d2c0c5c477bae66578391e7e29fcc6cdec47780a2d93d",
    "30720-100000": "ba32f6e9e3348e37c29095eee2dc78dcaa90cdc544e837b1df156c947ff91b93",
}
CORPUS = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
CASES = ("anchor", "tail1", "tail16", "shorter", "unrelated", "same")
STEPS = 16
ORDER = "ABBA"
CAPACITY = 32768


def settings(profile):
    ev.check(profile in PROFILES, "Unknown expert row profile")
    exact = profile == "lossless-plus"
    return {
        "router": True,
        "capacity": CAPACITY,
        "accelerated": True,
        "retain_prefill": True,
        "rust_delta": True,
        "rust_int8": not exact,
        "rust_gate_kv": exact,
    }


def fmt_ids(items):
    anchor = items["anchor"]

    def prefix(x):
        return next(
            (i for i, (p, q) in enumerate(zip(anchor, x, strict=False)) if p != q),
            min(len(x), len(anchor)),
        )

    return {k: [len(x), prefix(x), ev.fingerprint(x)] for k, x in items.items()}


def order(i):
    return CASES if i < 2 else (CASES[0], *reversed(CASES[1:]))


def memory(n):
    # Expert input and output BF16 rows and eight packed 64-bit descriptors
    # for each layer. Compact mode also owns the prompt ID tensor.
    return n * (40 * (2 * 2048 * 2 + 8 * 8) + 8)


def stats(s, n, name):
    raw = n - 7 if name == "shorter" else n
    rows = raw * 40
    want = {"rows", "hits", "jobs", "kept", "routes", "anchor_bytes", "bypassed"}
    ev.check(
        isinstance(s, dict)
        and set(s) == want
        and all(type(s[k]) is int and s[k] >= 0 for k in want - {"bypassed"})
        and s["rows"] == rows
        and s["anchor_bytes"] == memory(n)
        and s["bypassed"] is (name == "unrelated")
        and s["hits"] <= rows
        and 8 * (rows - s["hits"]) <= s["routes"] <= 8 * rows
        and s["kept"] <= s["jobs"] <= 40 * 6 * 4352,
        "Impossible reuse counters",
    )
    if name == "unrelated":
        ev.check(
            s["jobs"] == 0 and s["hits"] == 0, "Unexpected work for unrelated prompt"
        )
        return
    ev.check(
        s["jobs"] > 0 and (s["routes"] == 0) == (s["hits"] == rows) == (s["kept"] == 0),
        "Missing routed work or wrong full hit",
    )
    if name == "anchor":
        ev.check(
            s["hits"] == 0 and s["jobs"] == s["kept"], "Anchor must run every expert"
        )
    elif name == "same":
        ev.check(s["hits"] == rows, "Missing identical replay")
    elif name.startswith("tail"):
        ev.check(s["hits"] < rows, "Edited input must miss")


def proof(x, length):
    ev.check(
        x.keys() == {"ids", "logits", "shape", "scores", "cache"}
        and x["shape"] == [STEPS, ev.V],
        "Invalid logits extent",
    )
    for k in ("ids", "logits", "scores"):
        ev.sha(x[k])
    ev.check(x["logits"] != x["scores"], "Missing EOS suppression")
    return ev.cache_size(x["cache"], length + STEPS - 1)


def timing(row, name, arm, n):
    ev.check(
        row["case"] == name
        and all(
            type(row[k]) is int and row[k] > 0 for k in ("first_ns", "total_ns", "peak")
        )
        and row["first_ns"] < row["total_ns"],
        "Invalid request order or timer",
    )
    if arm == "A":
        ev.check(row["reuse"] is None, "Baseline reused expert rows")
    else:
        stats(row["reuse"], n, name)
        ev.check(row["peak"] >= memory(n), "Impossible memory")


def result(series):
    def total(k, arm):
        return sum(x[k] for x in series[arm])

    def gain(x, y):
        return (x / y - 1) * 100

    a, b = series["A"], series["B"]
    ev.check(len(a) == len(b) == 2, "Missing paired request")
    ev.check(b[0]["reuse"] == b[1]["reuse"], "Unstable routing counters")
    s = b[0]["reuse"]
    return {
        "first_ms": {arm: total("first_ns", arm) / 2e6 for arm in "AB"},
        "wall_ms": {arm: total("total_ns", arm) / 2e6 for arm in "AB"},
        "first_gain_pct": gain(total("first_ns", "A"), total("first_ns", "B")),
        "wall_gain_pct": gain(total("total_ns", "A"), total("total_ns", "B")),
        "ordered_first_pct": [
            gain(x["first_ns"], y["first_ns"]) for x, y in zip(a, b, strict=True)
        ],
        "wall_delta_ms": (total("total_ns", "A") - total("total_ns", "B")) / 2e6,
        "peak": {arm: max(x["peak"] for x in series[arm]) for arm in "AB"},
        "row_hits_pct": 100 * s["hits"] / s["rows"],
        "route_skip_pct": 100 * (1 - s["routes"] / (8 * s["rows"])),
        "bypassed": s["bypassed"],
    }


def family(key, d):
    n = int(key.split("-")[0])
    series = {name: {"A": [], "B": []} for name in CASES}
    inputs = d["inputs"]
    ev.check(
        ev.fingerprint(inputs) == INPUTS[key] and set(inputs) == set(CASES),
        "Unexpected WikiText inputs",
    )
    proofs = {}
    count = 0
    for i, (passage, arm) in enumerate(zip(d["passes"], ORDER, strict=True)):
        ev.check(passage["arm"] == arm, "Changed ABBA order")
        for name, row in zip(order(i), passage["records"], strict=True):
            timing(row, name, arm, n)
            p = row["proof"]
            ev.check(
                proofs.setdefault(name, p) == p,
                "Changed output, logits, scores or cache",
            )
            elements = proof(p, inputs[name][0])
            if i == 0:
                count += elements
            series[name][arm].append(row)
    ev.check(
        proofs["anchor"] == proofs["same"]
        and all(proofs["anchor"]["logits"] != proofs[k]["logits"] for k in CASES[1:-1]),
        "Probe alias",
    )
    results = {k: result(v) for k, v in series.items()}

    def bundle(queries):
        totals = {a: sum(results[k]["wall_ms"][a] for k in queries) for a in "AB"}
        return {"wall_ms": totals, "gain_pct": 100 * (totals["A"] / totals["B"] - 1)}

    return {
        "cases": results,
        "bytes": memory(n),
        "cache": count,
        "ids": len(CASES) * STEPS,
        "logits": len(CASES) * STEPS * ev.V,
        "pair": bundle(("anchor", "tail1")),
        "edits": bundle(CASES[:4]),
        "with_miss": bundle(CASES[:5]),
    }


def audit(d, refs, profile, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["model_cache"] == refs[3]
        and d["control"] == ev.fingerprint(refs[1])
        and d["settings"] == settings(profile)
        and d["corpus"] == CORPUS
        and d["steps"] == STEPS
        and list(d["families"]) == list(INPUTS)
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Changed weights or protocol",
    )
    return {k: family(k, v) for k, v in d["families"].items()}


def original(d, refs, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == "reference"
        and d["settings"] == {}
        and d["control"] == ev.fingerprint(refs[0])
        and d["corpus"] == CORPUS
        and d["steps"] == STEPS
        and d["model_cache"] is None
        and list(d["families"]) == list(INPUTS),
        "Changed original checkpoint or inputs",
    )
    for key, m in d["families"].items():
        ev.check(
            ev.fingerprint(m["inputs"]) == INPUTS[key]
            and list(m["proofs"]) == list(CASES[:-1]),
            "Changed native probes",
        )
        for name, x in m["proofs"].items():
            proof(x, m["inputs"][name][0])


def compare_original(d, native):
    ev.check(
        d["profile"] == "lossless-plus" and d["build"] == native["build"],
        "Expected the paired BF16 run",
    )
    for key, x in d["families"].items():
        y = native["families"][key]
        ev.check(x["inputs"] == y["inputs"], "Different native requests")
        for step in x["passes"]:
            for row in step["records"]:
                name = "anchor" if row["case"] == "same" else row["case"]
                ev.check(
                    row["proof"] == y["proofs"][name],
                    "Unmatched native result " + key + " " + name,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common.q.args(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    rows = {}
    for profile in PROFILES:
        refs = common.references(a, profile)
        d = ev.read(a.folder / (profile + ".json"))
        results = audit(d, refs, profile, a.git)
        if profile == "lossless-plus":
            native = ev.read(a.folder / "reference.json")
            original(native, refs, a.git)
            compare_original(d, native)
        rows[profile] = results
        for tag, y in results.items():
            print(
                profile,
                tag,
                "anchor + three edits",
                round(y["edits"]["gain_pct"], 3),
                "%",
            )
    dest = a.folder / "summary.json"
    raw = json.dumps(rows, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if a.write:
        dest.write_text(raw)
    ev.check(dest.read_text() == raw, "Stale reuse measurements")


if __name__ == "__main__":
    main()
