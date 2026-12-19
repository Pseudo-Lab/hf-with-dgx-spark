"""Check 8 and 16 independent short DeltaNet streams in the fixed W3 worker."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import evidence as ev
import group_prefill_check as group
import prefill_join_check as joined
import retrieval_check
import state_bits_check as bits

OUT = group.OUT.parent / "prefill-chunk"
SOURCES = joined.SOURCES | {
    "prefill_chunk_run.py",
    "prefill_chunk_check.py",
    "torch-ext/gb10_qwen4_lowbit/prefill_chunk.py",
}
PROFILES = {
    f"{tag}{width}": (width, tag) for width in (8, 16) for tag in ("cut", "chunk")
}
ORDER = list(PROFILES) + list(reversed(PROFILES))
CALLS = joined.CALLS + ("prompt_chunk",)
options = joined.options
inputs = joined.inputs


ATTN = "8144b79537fddb99ab279ac0ac1ae47a02810ced4450940dd4ba55e8e1f4b246"


def boundary(results):
    reference = []
    for rows in (8, 16):
        for n in range(33, 129):
            # At token index 33 the short tree adds both halves to -1
            # together. The two-chunk tree rounds each addition first.
            changed = 34 <= n <= 64
            ref = "bf800001" if changed else "bf800000"
            reference.append(
                [
                    rows,
                    n,
                    ref,
                    "bf800000",
                    ref,
                    rows * 32 * (64 if n <= 64 else 128),
                    rows * 32 * 31 if changed else 0,
                ]
            )
    ev.check(results == reference, "Changed reference cumsum order")


def expected(mode):
    width, tag = PROFILES[mode]
    return joined.expected(f"cut{width}") | {
        "prompt_chunk": (128 // width) * 30 if tag == "chunk" else 0
    }


def trial(row, mode, control, proof=False):
    width, _ = PROFILES[mode]
    ev.check(row["mode"] == mode, "Wrong chunk mode")
    data = dict(row, mode=f"cut{width}")
    if proof:
        ev.check(row["calls"] == expected(mode), "Missing grouped launches")
        data["calls"] = {k: row["calls"][k] for k in joined.CALLS}
    joined.trial(data, data["mode"], control, proof)


def audit(d, source, git):
    refs, prior, cuts = source
    ev.check(
        len(prior["inputs"]) == 128
        and all(65 <= p["length"] <= 128 for p in prior["inputs"]),
        "Unexpected chunk count",
    )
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
    ev.check(d["attention_ptx"] == ATTN, "Different short DeltaNet module")
    boundary(d["boundaries"])
    if git:
        rev = d["build"][bits.period.summarize.ATTN.name]["kernel"]["commit"]
        ptx = subprocess.check_output(
            ["git", "show", rev + ":" + bits.PATH], cwd=ev.HERE
        )
        ev.check(hashlib.sha256(ptx).hexdigest() == ATTN, "Unexpected attention PTX")
    for row, mode in zip(d["proofs"], PROFILES, strict=True):
        trial(row, mode, prior, True)
    for row, mode in zip(d["runs"], ORDER, strict=True):
        trial(row, mode, prior)
    s = {
        mode: group.stats([r for r in d["runs"] if r["mode"] == mode])
        for mode in PROFILES
    }
    for mode, (width, _) in PROFILES.items():
        baseline = s["cut" + str(width)]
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
