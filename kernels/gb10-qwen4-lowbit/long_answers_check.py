"""Compare complete Korean answers on one fixed 32K Qwen4 decoder."""

import argparse
import json
from pathlib import Path

import delta_scan_check as scan
import evidence as ev
import ranked_inputs as text
import ranked_suffix_check as old
import retrieval_check
import search_check

OUT = ev.OUT.parent / "long-answers"
CAP = 32768
ORDER = "ABBABAAB"
SOURCES = (
    old.SOURCES
    | scan.SOURCES
    | {
        "long_answers_run.py",
        "long_answers_check.py",
    }
)
CASES = {f"{cap}-{task}": (cap, task) for cap in text.LENGTH for task in text.rows(cap)}
BIG = "32768-table"


def control(a):
    base = ev.read(a.records / "reference.json")
    ev.validate(base, base)
    native = {}
    for cap in text.LENGTH:
        data = ev.read(a.ranked / f"{cap}-reference.json")
        old.verify(data, base, None, cap, git=a.git)
        native[str(cap)] = data
    return base, native


def placement(layout):
    expected = {
        "capacity": CAP,
        "depth": 7,
        "expert_tiles": [8, 32, 32, 32],
        "attn_tiles": [16, 32, 32, 32],
        "mixer": [False, True, True, True],
        "gate_kv": 50,
        "head": 271173632,
        "retained": 3196059648,
        # Each wide block uses linked 16-position launches at 10 layers
        # for two warmups and one capture.
        "ranked_eights": 30,
        "ranked_sixteens": 30 * sum(k // 16 for k in old.WIDE),
    }
    ev.check(
        ev.fingerprint(layout) == ev.fingerprint(expected), "Wrong 32K decoder layout"
    )


def expected(key, arm):
    ev.check(arm in ("A", "B"), "Unknown prefill path")
    n = text.LENGTH[CASES[key][0]]
    b = arm == "B"
    return {
        "scan": {"delta_scan": 30} if b else {},
        "fusion": {"fused_delta_prepare": 30} if b else {},
        "qsa": {"attend_sparse": 10} if b and n > 2048 else {},
        "join": {"residual_norm": 79, "consumed": 79} if b else {},
    }


def outputs(controls, key):
    cap, task = CASES[key]
    return controls[str(cap)]["proof"]["reference"][task]


def pair(key, sample, proof):
    cap, task = CASES[key]
    rows = sample["runs"]
    ev.check(
        sample["input"] == text.metadata(cap)[task]
        and sample["proof"]
        == {k: {"output": proof, "calls": expected(key, k)} for k in "AB"}
        and len(rows) == len(ORDER),
        "Missing coverage or divergent full logits, greedy IDs or state",
    )
    # old.check_runs verifies the cache, all token and draft counts, large
    # projections and identical proposed, copied and accepted spans per task.
    timing = []
    for arm, r in zip(ORDER, rows, strict=True):
        ev.check(
            r["arm"] == arm and r["calls"] == expected(key, arm),
            "Changed order or Rust launches",
        )
        timing.append({"method": "mixer", "samples": {task: r["sample"]}})
    old.check_runs(timing, {task: proof}, False, ("mixer",) * len(rows))
    result = {"tokens": proof["tokens"]}
    records = [r["sample"] for r in rows]
    for k in ("first", "total", "decode"):
        values = [
            r[k + "_ns"] if k != "decode" else r["last_ns"] - r["first_ns"]
            for r in records
        ]
        result[k] = scan.pairs(values, ORDER, 1e6)
    for k in ("total", "decode"):
        tokens = proof["tokens"] - (k == "decode")
        result[k]["tps"] = [
            tokens * ORDER.count(arm) * 1e3 / ms
            for arm, ms in zip("AB", result[k]["sums"], strict=True)
        ]
    return result


def aggregate(cases):
    profiles = {}
    for name in ("first", "total", "decode"):
        times = [sum(v[name]["sums"][i] for v in cases.values()) for i in (0, 1)]
        tokens = sum(
            v["tokens"] - (name == "decode") for v in cases.values()
        ) * ORDER.count("A")
        item = {
            "sums": times,
            "ratio": times[0] / times[1],
            "wins": sum(v[name]["wins"] for v in cases.values()),
        }
        if name != "first":
            item["tps"] = [tokens * 1e3 / ms for ms in times]
        profiles[name] = item
    return profiles


def audit(d, refs, git):
    base, native = refs
    retrieval_check.provenance(d, base, SOURCES, git, builds=search_check.BUILDS)
    placement(d["layout"])
    ev.check(
        d["settings"]
        == {"mode": "mixer", "dense": "extended", "capacity": CAP, "rust_pack": True}
        and d["draft_bytes"] == 581592576
        and d["traces"] == ev.fingerprint(base["traces"])
        and d["native"] == {k: v["verified"] for k, v in native.items()}
        and list(d["cases"]) == list(CASES)
        and type(d["peak"]) is int
        and d["peak"] > 0
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Missing long prompts or wrong model and decoder",
    )
    cases = {k: pair(k, case, outputs(native, k)) for k, case in d["cases"].items()}
    return {
        "cases": cases,
        "all": aggregate(cases),
        "sparse": aggregate(
            {k: v for k, v in cases.items() if text.LENGTH[CASES[k][0]] > 2048}
        ),
    }


def args(p):
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--ranked", type=Path, default=old.OUT)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    out = audit(ev.read(a.folder / "answers.json"), control(a), a.git)
    payload = json.dumps(out, indent=2, allow_nan=False, sort_keys=True) + "\n"
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(payload)
    ev.check(path.read_text() == payload, "Stale long-answer summary")
    print("All six", out["all"])
    print("Longest", out["cases"][BIG]["total"])


if __name__ == "__main__":
    main()
