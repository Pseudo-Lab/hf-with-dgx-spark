"""Check same-model W3 expert variants on single-request draft verification."""

import argparse
import json
from pathlib import Path

import code4k_check as base
import evidence as ev
import retrieval_check
import search_check

OUT = base.inputs.OUT.parent / "vector-draft"
SOURCES = base.SOURCES | {"vector_draft_check.py", "vector_draft_run.py"}
PROFILE = base.RING
WIDTHS = {base.SERIES: [2, 3, 4, 5, 6, 7, 8, 16], "draft-rust": [2, 3, 4, 6, 8]}
ORDER = ("routes", "vectors", "vectors", "routes")


def options(p):
    base.prior.common.q.args(p)
    p.add_argument("--prior", type=Path, default=base.inputs.OUT)


def reference(a):
    ref = ev.read(a.prior / (base.NATIVE + ".json"))
    base.audit(ref, a, base.NATIVE, None)
    w = ev.read(a.prior / (PROFILE + ".json"))
    base.audit(w, a, PROFILE, ref)
    return w


def layout(name, n):
    ev.check(name in ORDER and n in WIDTHS[base.SERIES], "Unknown verification layout")
    seq = (
        ["gather_vectors", "w3_vectors_up", "w3_vectors_down"]
        if name == "vectors"
        else ["w3_up4" if n == 8 else "w3_up", "w3_down"]
    )
    return seq * 40


def validate_capture(names, method, tag):
    ev.check(
        names == [item for n in WIDTHS[method] for item in layout(tag, n)],
        "Mixed verifier dispatch",
    )


def summarize(runs, prior, proof, method):
    groups = {label: [] for label in ORDER}
    for record, tag in zip(runs, ORDER, strict=True):
        ev.check(record["layout"] == tag, "Changed verifier order")
        groups[tag].append(record["rows"])
    result = {}
    for name, observations in groups.items():
        result[name] = base.rates(observations, proof, method, False)
        for trial, control in zip(observations, prior, strict=True):
            for x, y in zip(trial, control, strict=True):
                ev.check(
                    x["events"] == y["events"] and x["lane"] == y["lane"],
                    "Different proposals, accepted lengths or replay schedule",
                )
    a, b = (result[k] for k in ORDER[:2])
    for field in ("wall_tps", "decode_tps"):
        result[field] = b[field] / a[field]
    for metric in ("wall", "decode"):

        def time(row, metric=metric):
            return sum(
                (e["total_ns"] if metric == "wall" else e["last_ns"] - e["first_ns"])
                for e in row
            )

        result[metric + "_pairs"] = [
            time(x) / time(y) for x, y in zip(*groups.values(), strict=True)
        ]
    return result


def audit(d, a, prior):
    profile = PROFILE
    original, ctrl, sha = base.controls(a, profile)
    retrieval_check.provenance(d, original, SOURCES, a.git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["cache"] == sha == prior["cache"]
        and d["inputs"] == prior["inputs"]
        and d["prior"] == prior["verified"]
        and d["target"] == ev.fingerprint(ctrl["traces"])
        and 0 < d["peak"] < 100 * (1 << 30)
        and list(d["methods"]) == list(WIDTHS)
        and d["capacity"] == base.CAPACITY
        and d["rust_w3"] is True
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Wrong build, target weights or inputs",
    )
    proof = prior["arms"][base.DIRECT]["proof"]
    result = {"volume": base.proof_size(proof, d["inputs"]), "methods": {}}
    for method, row in d["methods"].items():
        ref = prior["arms"][method]
        ev.check(
            row["settings"] == ref["settings"]
            and row["draft"] == ref["draft"]
            and row["prefill_bytes"] == ref["prefill_bytes"]
            and row["widths"] == WIDTHS[method]
            and row["preflight"] == sum(WIDTHS[method])
            and list(row["arms"]) == list(ORDER[:2]),
            "Changed verification policy",
        )
        for name, arm in row["arms"].items():
            validate_capture(arm["kernels"], method, name)
            ev.check(arm["proof"] == proof, "Changed scores, IDs or cache")
        result["methods"][method] = summarize(row["runs"], ref["runs"], proof, method)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "result.json"), a, reference(a))
    sha = a.folder / "summary.json"
    if a.write:
        sha.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(sha) == result, "Stale W3 verification summary")
    print(
        "Checked W3 dispatch, proposal events and complete target equality",
        result["volume"],
    )
