"""Validate a disjoint prompt comparison with and without pipelined Rust QSA."""

import argparse
import json
from pathlib import Path

import attention_prefix_check as anchors
import delta_scan_check as scans
import evidence as ev
import expert_rows_check as prior
import retrieval_check
import search_check

OUT = ev.OUT.parent / "pipelined-qsa"
SOURCES = scans.SOURCES | {
    "pipelined_qsa_run.py",
    "pipelined_qsa_check.py",
    "attention_prefix_check.py",
}
# (start, previous family, case). No overlap with either discovery input.
PROMPTS = {
    "4096": (40000, None, None),
    "8185": (5000, "8192-5000", "shorter"),
    "16384": (72000, None, None),
    "30713": (100000, "30720-100000", "shorter"),
    "30720": (173000, "30720-5000", "unrelated"),
}
ORDER = "ABBABAABABBA"
MICRO = "ABBABAAB" * 2
LAYERS = (3, 39)
SCAN_CALLS = {"delta_scan": 30}


def references(a, profile):
    refs, experts = anchors.references(a, profile)
    control = ev.read(a.scan / (profile + ".json"))
    scans.audit(control, refs, profile, a.git)
    if profile == "lossless-plus":
        native = ev.read(a.scan / "reference.json")
        scans.audit(native, refs, "reference", a.git)
        scans.compare(control, native)
    selected = {}
    for key, (start, family, name) in PROMPTS.items():
        n = int(key)
        if family is None:
            offset, digest = scans.INPUTS[key]
            ev.check(offset == start, "Wrong scan offset")
            proof = control["cases"][key]["runs"][0]["proof"]
        else:
            f = experts["families"][family]
            length, _, digest = f["inputs"][name]
            ev.check(length == n, "Wrong family length")
            proof = next(
                r["proof"] for r in f["passes"][0]["records"] if r["case"] == name
            )
        ev.sha(digest)
        prior.proof(proof, n)
        selected[key] = {"input": [start, digest], "proof": proof}
    return refs, selected


def operator(n, data):
    output = data["bits"]
    ev.check(
        data["order"] == MICRO
        and data["elements"] == n * 4096
        and set(output) == {"A", "B", "sdpa"}
        and len(set(output.values())) == 1
        and set(data["operands"]) == {"query", "key", "value", "mask"},
        "Wrong attention path, layout or output",
    )
    for digest in [*output.values(), *data["operands"].values()]:
        ev.sha(digest)
    return scans.pairs(data["ms"], MICRO, 1)


def trial(key, data, expected):
    n = int(key)
    ev.check(
        data["input"] == expected["input"]
        and len(data["runs"]) == len(ORDER)
        and list(data["operators"]) == [str(layer) for layer in LAYERS],
        "Wrong inputs, run count or layer count",
    )
    proof = expected["proof"]
    cache_size = prior.proof(proof, n)
    ops = data["operators"]
    ev.check(
        ops["3"]["operands"]["query"] != ops["39"]["operands"]["query"],
        "Duplicate QSA layer data",
    )
    metrics = {k: operator(n, v) for k, v in ops.items()}
    records = data["runs"]
    for arm, r in zip(ORDER, records, strict=True):
        prior.timing(r, key, "A", n)
        ev.check(
            r["arm"] == arm
            and r["scan"] == SCAN_CALLS
            and r["qsa"] == ({"attend_prefetch": 10} if arm == "B" else {})
            and r["proof"] == proof,
            "Changed attention execution, scan, IDs, logits, scores or state",
        )
    return {
        "first_ms": scans.pairs([x["first_ns"] for x in records], ORDER, 1e6),
        "wall_ms": scans.pairs([x["total_ns"] for x in records], ORDER, 1e6),
        "peak": {a: max(x["peak"] for x in records if x["arm"] == a) for a in "AB"},
        "operators": metrics,
        "cache": cache_size,
    }


def audit(d, refs, ctrl, profile, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["settings"] == prior.settings(profile)
        and d["steps"] == prior.STEPS
        and d["corpus"] == prior.CORPUS
        and d["model_cache"] == refs[3]
        and d["control"] == ev.fingerprint(ctrl)
        and list(d["cases"]) == list(PROMPTS)
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Different configuration, inputs, checkpoint or build",
    )
    results = {k: trial(k, v, ctrl[k]) for k, v in d["cases"].items()}
    out = {"by_length": results}
    for metric in ("first_ms", "wall_ms"):
        a, b = (sum(r[metric]["sums"][j] for r in results.values()) for j in range(2))
        out[metric] = {
            "sums": [a, b],
            "ratio": a / b,
            "wins": sum(x[metric]["wins"] for x in results.values()),
        }
    return out


def args(p):
    anchors.args(p)
    p.add_argument("--scan", type=Path, default=scans.OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    outputs = {}
    build = None
    for profile in prior.PROFILES:
        d = ev.read(a.folder / (profile + ".json"))
        outputs[profile] = audit(d, *references(a, profile), profile, a.git)
        if not build:
            build = d["build"]
        ev.check(build == d["build"], "Different packages")
        print(profile, outputs[profile]["first_ms"])
    file = a.folder / "summary.json"
    s = json.dumps(outputs, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        file.write_text(s)
    ev.check(file.read_text() == s, "Stale pipelined attention timings")


if __name__ == "__main__":
    main()
