"""Audit same-weight greedy controls, wide packed verification and 17 independent slots."""

import argparse
import json
from pathlib import Path

import evidence as ev
import lookup_check as lookup
import lookup_tasks as tasks
import micro_check as micro
import retrieval_check
import search_check

OUT = ev.OUT.parent / "packed-lookup"
SOURCES = (
    micro.SOURCES | lookup.SOURCES | {"packed_lookup_run.py", "packed_lookup_check.py"}
)
PROFILES = (micro.PEER, micro.PROFILE)
PLAN = ("mtp", "lookup", "wide", "wide", "lookup", "mtp")
CAP = 2048
WIDTH = 17
# The nine-row projection stripe issues 5 + 4 attention rows. The
# other eight-row stripe fits into one attention launch.
PARTS = (5, 4, 8)
PREFIX = 16


def sources(a, profile):
    ev.check(profile in PROFILES, "Unknown layout")
    ref, _, peer = micro.controls(a.records, a.panel, a.parity, a.git)
    native = ev.read(a.edits / "reference.json")
    lookup.audit(native, ref, None, git=a.git, expanded=True)
    if profile == micro.PROFILE:
        payload = ev.read(a.micro / "weights.json")
        micro.weights(payload, ref, peer, a.git)
        control = ev.read(a.micro / "classic.json")
        micro.classic(control, payload, ref, a.git)
        sha = payload["cache"]
    else:
        control, sha = peer, peer["cache"]["sha256"]
    return ref, native, control, sha


def inspect(d, refs, git, profile, mode):
    ref, native, control, sha = refs
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    lookup.inputs(d["inputs"], expanded=True)
    ev.check(
        len({b["kernel"]["commit"] for b in d["build"].values()}) == 1
        and d["control"] == control["verified"]
        and d["cache"] == sha
        and d["reference"] == native["verified"]
        and d["inputs"] == native["inputs"]
        and d["profile"] == profile
        and d["capacity"] == CAP
        and d["mode"] == mode
        and d["traces"] == ev.fingerprint(control["traces"])
        and type(d["peak"]) is int
        and d["peak"] > 0,
        "Unmatched model or controls",
    )


def classic(d, refs, git, profile):
    inspect(d, refs, git, profile, "classic")
    rows = d["proof"]["reference"]
    lookup.proofs(rows, tasks.expanded(), d["inputs"])
    ev.check(d["prefix"].keys() == rows.keys(), "Incomplete prefix comparison")
    for k, r in d["prefix"].items():
        ev.check(
            r["tokens"] == PREFIX < rows[k]["tokens"]
            and not r["eos"]
            and r["output"] == lookup.engines.digest(rows[k]["ids"][:PREFIX]),
            "Prefix IDs",
        )
        ev.sha(r["logits"])
        ev.cache_size(r["cache"], len(d["inputs"][k]) + PREFIX - 1)


def shared(d, refs, control, git, profile, mode):
    inspect(d, refs, git, profile, mode)
    ev.check(
        d["classic"] == control["verified"]
        and all(
            d[k] == control[k]
            for k in ("sources", "build", "cache", "traces", "inputs")
        )
        and d["prefill_bytes"] == micro.greedy_check.RESIDENT
        and d["delta_bytes"] == 7864320
        and type(d["gate_kv_bytes"]) is int
        and d["gate_kv_bytes"] >= 0
        and (d["gate_kv_bytes"] > 0) == (profile == micro.PEER)
        and d["peak"] >= d["prefill_bytes"],
        "Mismatched comparison",
    )


def compare(d, refs, control, git, profile):
    shared(d, refs, control, git, profile, "edits")
    rows = control["proof"]["reference"]
    ev.check(
        d["proof"] == {m: ev.fingerprint(rows) for m in PLAN}
        and d["draft_bytes"] == micro.expert_check.draft_bytes(micro.expert_check.PACK)
        and d["packed_layers"] == 4
        and d["signed_bytes"] > 0
        and d["rust_ple"] is True
        and d["depth"] == 7
        and d["bits"] == micro.expert_check.PACK
        and d["peak"] >= d["prefill_bytes"] + d["draft_bytes"],
        "Wrong draft or text",
    )
    lookup.timings(d, PLAN, rows, tasks.expanded(), screened=False)
    ev.check(
        any(
            k == 127
            for run in d["runs"]
            for row in run["samples"].values()
            for _, k, _, _ in row["events"]
        ),
        "Did not exercise all eight panels",
    )


def orders():
    keys = list(tasks.expanded())
    base = (keys + keys)[:WIDTH]
    return (base, [(keys + keys)[i + 3] for i in reversed(range(WIDTH))])


def check_slots(d, control):
    ev.check(
        d["width"] == WIDTH and d["positions"] == PREFIX and d["parts"] == list(PARTS),
        "Expected three attention parts across two projection stripes",
    )
    ev.check(
        d["proof"]
        == [
            [ev.fingerprint(control["prefix"][key]) for key in order]
            for order in orders()
        ],
        "Mismatched slot state or prefix",
    )


def batch(d, refs, control, git, profile):
    shared(d, refs, control, git, profile, "batch")
    check_slots(d, control)


def totals(runs, keys):
    samples = [run["samples"][k] for run in runs for k in keys]
    n = sum(s["tokens"] for s in samples)
    d = sum(s["last_ns"] - s["first_ns"] for s in samples)
    w = sum(s["total_ns"] for s in samples)
    return {
        "decode": (n - len(samples)) * 1e9 / d,
        "wall": n * 1e9 / w,
        "requests": len(samples),
        "tokens": n,
    }


def summary(d, ctrl, native):
    prompts = tasks.expanded()
    output = ctrl["proof"]["reference"]
    bf16 = native["proof"]["reference"]
    groups = {
        "all": list(prompts),
        "edit": [k for k, x in prompts.items() if x.expected is not None],
        "other": [k for k, x in prompts.items() if x.expected is None],
        "single": [
            k
            for k, x in prompts.items()
            if x.expected is not None and k not in ("ledger", "rename")
        ],
        "repeated": ["ledger", "rename"],
    }
    same = [k for k, x in output.items() if x["ids"] == bf16[k]["ids"]]

    def collect(method, keys):
        runs = [r for r in d["runs"] if r["method"] == method]
        return {**totals(runs, keys), "repeats": [totals([r], keys) for r in runs]}

    return {
        "edit_correct": [
            k for k in groups["edit"] if output[k]["decoded"] == prompts[k].expected
        ],
        "same_ids_as_bf16": same,
        "same_logits_as_bf16": [
            k for k, x in output.items() if x["logits"] == bf16[k]["logits"]
        ],
        "positions": sum(x["tokens"] for x in output.values()),
        "cases": {
            k: {m: lookup.stats(m, k, d, output[k]) for m in dict.fromkeys(PLAN)}
            for k in prompts
        },
        "groups": {
            g: {m: collect(m, keys) for m in dict.fromkeys(PLAN)}
            for g, keys in groups.items()
        },
    }


def inputs(p):
    p.add_argument("--panel", type=Path, default=ev.OUT.parent / "holdout")
    p.add_argument("--parity", type=Path, default=ev.OUT.parent / "parity-model")
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--micro", type=Path, default=micro.OUT)
    p.add_argument("--edits", type=Path, default=lookup.OUT.with_name("lookup-127"))


def report(a):
    result = {}
    for profile in PROFILES:
        refs = sources(a, profile)
        folder = a.folder / profile
        base = ev.read(folder / "classic.json")
        classic(base, refs, a.git, profile)
        if a.root:
            lookup.recheck(a.root, base, expanded=True)
        d = ev.read(folder / "edits.json")
        compare(d, refs, base, a.git, profile)
        batch(ev.read(folder / "batch.json"), refs, base, a.git, profile)
        result[profile] = summary(d, base, refs[1])
        print(
            profile,
            result[profile]["positions"],
            "positions,",
            WIDTH,
            "slots verified twice",
        )
    data = (
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    dest = a.folder / "summary.json"
    if a.write:
        dest.write_bytes(data)
    ev.check(dest.read_bytes() == data, "Stale comparison")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--root", type=Path)
    report(p.parse_args())
