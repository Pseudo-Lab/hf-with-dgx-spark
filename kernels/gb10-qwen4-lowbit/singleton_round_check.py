"""Verify exact one-row BF16 ties, rerun coverage, original and repaired sources."""

import argparse
import json
from collections import defaultdict
from itertools import chain
from pathlib import Path

import evidence as ev
import gate_round_check as gate
import summarize

OUT = ev.OUT.parent / "singleton-round"
PREVIOUS = "adbdb86d8f44573dfd3e7c6b3600315f263099b5"
CURRENT = "5bf2972104c90de278e81ddc99f81a7c4762a039"
COMMITS = {
    PREVIOUS: "0c5bc999a2e17434ddd9e0ae7e4fb0b7dd7de36a25944d2772fdf9179835057e",
    CURRENT: "3a3fcdfc872bd7ea661952df065f8f35e0a46a4f34724e0ccd25027e56130fd4",
}
FILES = (
    "device.ptx",
    "kernels.py",
    "front.py",
    "dense.py",
    "exponent.py",
    "w3.py",
    "tc_matrix.py",
    "microscale.py",
    "mixed.py",
    "lossless.py",
    "trellis.py",
)
POWERS = (0, -114, -116, -118, -120, -122, -124, -126, -128, -130, -131, -132, -133)
SHAPES = ((1024, 2048), (2048, 512))
TYPES = ("tie", "raw", "w3", "p4")
VERSIONS = set(gate.VERSIONS)


def symbols(before):
    return {
        f"{p}_one_{s}"
        for s in ("up", "down")
        for p in ("mixed", "zip", "vzip", "exp", "p4", "w3")
        if s == "up" or p != "p4" and (p != "w3" or not before)
    }


def methods(name, k, before):
    t = {"raw"}
    r = set()
    if name in ("tie", "raw"):
        t.add("lossless")
        r.update(("exp", "zip", "vzip"))
    if name != "raw":
        r.add("mixed")
        t.add("packed")
        if name == "p4":
            if k == 2048:
                r.add("p4")
        elif k == 2048 or not before:
            r.add("w3")
    return t, r


def differences(y, ref, tie, m, *, after):
    if tie:
        expect = list(chain.from_iterable(gate.values(True)))
        split = list(chain.from_iterable(gate.values(False)))
        ev.check(
            ref == expect and all(type(i) is int for i in ref),
            "Different integer oracle",
        )
        ev.check(
            all(
                type(z) is int and z in (p, q)
                for z, p, q in zip(y, expect, split, strict=True)
            ),
            "Unexpected signed BF16 result",
        )
        changed = m * sum(i != j for i, j in zip(y, expect, strict=True))
    else:
        count, h = y
        ev.sha(h)
        ev.check(ref[0] == 0 and len(ref) == 2, "Invalid reference count")
        ev.sha(ref[1])
        ev.check(
            type(count) is int
            and 0 <= count <= 8 * m
            and (count == 0) == (h == ref[1]),
            "Mismatched digest or count",
        )
        changed = count
    ev.check(not after or changed == 0, "Regression in a current projection")
    return changed


def audit_one(d, before, git):
    rev = PREVIOUS if before else CURRENT
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Edited measurement",
    )
    ev.check(
        d["commit"] == rev
        and set(d["sources"]) == set(FILES)
        and d["assemblers"] == gate.ASSEMBLERS
        and d["sources"]["device.ptx"] == COMMITS[rev],
        "Different revision or executable",
    )
    for name, value in d["sources"].items():
        ev.sha(value)
        if git:
            path = ev.HERE / "torch-ext/gb10_qwen4_lowbit" / name
            ev.check(summarize.historical(rev, path) == value, "Different source file")
    measured = d["measurements"]
    ev.check(
        set(measured) == {f"{k}_{name}" for _, k in SHAPES for name in TYPES},
        "Missing matrix family",
    )
    refs = {}
    score = defaultdict(lambda: [0, 0])
    for m, k in SHAPES:
        for name in TYPES:
            label = f"{k}_{name}"
            sample = measured[label]
            ev.sha(sample["weights"])
            tie = name == "tie"
            t, r = methods(name, k, before)
            refs[label] = [sample["weights"]]
            ev.check(
                len(sample["cases"]) == (1 if tie else len(POWERS)), "Missing exponent"
            )
            for a in sample["cases"]:
                ev.sha(a["x"])
                ref = a["reference"]
                refs[label].append([a["x"], ref])
                ev.check(
                    set(a["triton"]) == t
                    and set(a["rust"]) == VERSIONS
                    and all(set(row) == r for row in a["rust"].values()),
                    "Missing implementation",
                )
                for version, results in {"triton": a["triton"], **a["rust"]}.items():
                    for op, actual in results.items():
                        key = f"{version}/{label}/{op}"
                        row = score[key]
                        row[0] += differences(actual, ref, tie, m, after=not before)
                        row[1] += m * (96 if tie else 8)
    if before:
        ev.check(
            any(
                delta
                for key, (delta, _) in score.items()
                if "triton/" in key and "_tie" in key
            ),
            "Legacy Triton counterexample absent",
        )
        ev.check(
            any(
                delta
                for key, (delta, _) in score.items()
                if "driver/" in key and "_tie" in key
            ),
            "Legacy PTX counterexample absent",
        )
    return refs, dict(score)


def verify(before, after, *, git=False):
    first, a = audit_one(before, True, git)
    second, b = audit_one(after, False, git)
    ev.check(first == second, "Inputs or PyTorch references differ")
    ev.check(
        set(a) < set(b)
        and set(b) - set(a)
        == {f"{v}/512_{name}/w3" for name in ("tie", "w3") for v in VERSIONS},
        "Unrelated coverage change",
    )
    return {
        tag: {
            "measured": scores,
            "versions": {
                version: [
                    sum(v[i] for k, v in scores.items() if k.startswith(version + "/"))
                    for i in (0, 1)
                ]
                for version in ("triton", *gate.VERSIONS)
            },
        }
        for tag, scores in (("legacy", a), ("current", b))
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = verify(
        ev.read(args.folder / "legacy.json"),
        ev.read(args.folder / "current.json"),
        git=args.git,
    )
    path = args.folder / "summary.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(result == ev.read(path), "Stale results")
    for label, row in result.items():
        print(label, row["versions"])


if __name__ == "__main__":
    main()
