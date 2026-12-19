"""Verify independent request state and timing for grouped DeltaNet projections."""

import argparse
import json
from pathlib import Path

import evidence as ev
import group_prefill_check as group
import prefill_shape_check as shape
import retrieval_check

OUT = group.OUT.parent / "prefill-join"
SOURCES = (
    group.SOURCES
    | shape.SOURCES
    | {
        "prefill_join_run.py",
        "prefill_join_check.py",
        "torch-ext/gb10_qwen4_lowbit/prefill_join.py",
        "torch-ext/gb10_qwen4_lowbit/prefill_group.py",
        "torch-ext/gb10_qwen4_lowbit/batch.py",
    }
)
PROFILES = {
    f"{tag}{width}": (width, None if tag == "base" else tag)
    for width in (8, 16)
    for tag in ("base", "join", "cut")
}
ORDER = list(PROFILES) + list(reversed(PROFILES))
CALLS = (
    "prompt_plan",
    "job_transfer",
    "shared_prompt_head",
    "prompt_projection",
    "prompt_qkv_z",
    "prompt_cut",
    "group_prefill_replay",
)


def options(p):
    group.wide.options(p)
    p.add_argument("--wide", type=Path, default=group.wide.OUT)
    p.add_argument("--group", type=Path, default=group.OUT)
    p.add_argument("--shape", type=Path, default=shape.OUT)


def inputs(a):
    ref = group.queue.references(a, group.wide.PROFILE)
    old = ev.read(a.group / "result.json")
    group.audit(old, ref, a.git)
    wide = ev.read(a.wide / "w3.json")
    cuts = ev.read(a.shape / "result.json")
    shape.audit(cuts, wide, a.git)
    ev.check(
        old["inputs"] == wide["inputs"] and old["source"] == wide["cache"],
        "Expected the same W3 worker",
    )
    return ref, old, cuts


def expected(mode):
    width, name = PROFILES[mode]
    count = 128 // width
    active = 0 if name is None else count
    return dict(
        zip(
            CALLS,
            (
                count * 40,
                count * 40,
                count,
                40 * active,
                30 * active,
                30 * active if name == "cut" else 0,
                0,
            ),
            strict=True,
        )
    )


def trial(row, mode, control, proof=False):
    width, _ = PROFILES[mode]
    ev.check(row["mode"] == mode and len(row["waves"]) == 4, "Wrong prefill arm")
    if proof:
        ev.check(
            row["calls"] == expected(mode) and group.positive(row["setup_ns"]),
            "Wrong prefill calls or missing preparation",
        )
        ev.check(
            [it for w in row["waves"] for it in w["proof"]] == control["serial"],
            "Changed FP32 vocabulary or cache",
        )
    for w, v in zip(row["waves"], control["proofs"][0]["waves"], strict=True):
        fields = {"events", "tokens", "elapsed"}
        ev.check(
            set(w) == (fields | {"proof"} if proof else fields)
            and w["tokens"] == v["tokens"],
            "Changed token IDs or timing fields",
        )
        if proof:
            ev.check(len(w["proof"]) == 32, "Missing slot state")
        group.timing(w, "emit", emit_width=width)


def audit(d, source, git):
    refs, prior, cuts = source
    retrieval_check.provenance(
        d, refs[0], SOURCES, git, builds=group.search_check.BUILDS
    )
    ev.check(
        d["parents"] == [prior["verified"], cuts["verified"]]
        and d["input_hash"] == ev.fingerprint(prior["inputs"])
        and d["source"] == prior["source"]
        and d["limit"] == group.LIMIT
        and d["settings"] == prior["settings"]
        and d["calls"] == prior["calls"]
        and group.positive(d["peak"])
        and d["peak"] < (74 << 30),
        "Wrong weights, graph or source",
    )
    for row, mode in zip(d["proofs"], PROFILES, strict=True):
        trial(row, mode, prior, True)
    for row, mode in zip(d["runs"], ORDER, strict=True):
        trial(row, mode, prior)
    s = {
        mode: group.stats([r for r in d["runs"] if r["mode"] == mode])
        for mode in PROFILES
    }
    for mode, (width, _) in PROFILES.items():
        baseline = s["base" + str(width)]
        s[mode]["speedup"] = baseline["seconds"] / s[mode]["seconds"]
        s[mode]["pairs"] = [
            a / b for a, b in zip(baseline["runs"], s[mode]["runs"], strict=True)
        ]
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    res = audit(ev.read(a.folder / "result.json"), inputs(a), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == res, "Stale comparison")
    print({k: v["seconds"] for k, v in res.items()})


if __name__ == "__main__":
    main()
