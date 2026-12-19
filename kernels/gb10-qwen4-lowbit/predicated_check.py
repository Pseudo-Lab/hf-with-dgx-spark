"""Audit a branch versus a predicated half-warp store on the same W3 graph."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

import evidence as ev
import paired_panel_check as panels
import retrieval_check
import search_check
import vocab32_check as wide32

OUT = wide32.OUT.parent / "predicated"
SOURCES = wide32.SOURCES | panels.EXTRA | {"predicated_check.py", "predicated_run.py"}
PREVIOUS = "25782f2dc5266d27cc5359e389c0a5f099e45a24"
BEFORE = "12605cb9c682ce64c38b2c8adaf14a6e6dc181c79e0b2a56e085e9c47b40309a"
AFTER = "021443aba92e57a4945f854bdc42a8efc5a551c99ad0cee70ec38d7f3f905f08"
PATH = "kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/device.ptx"
ORDER = ("branch", "predicated")
TRIALS = ORDER + ORDER[::-1]


def options(p):
    wide32.options(p)
    p.add_argument("--profile", type=Path, default=panels.profile.OUT)


def inputs(a):
    refs, prior = wide32.inputs(a)
    samples = ev.read(a.profile / "result.json")
    panels.profile.audit(samples, refs, a.git)
    return refs, prior, samples


def ptx(revision, expected):
    data = subprocess.check_output(["git", "show", revision + ":" + PATH], cwd=ev.HERE)
    ev.check(hashlib.sha256(data).hexdigest() == expected, "Mismatched code object")
    return data


def identities(d, git, *, revision=PREVIOUS, before=BEFORE, after=AFTER, order=ORDER):
    ev.check(
        d["predecessor"] == revision
        and d["ptx"] == dict(zip(order, (before, after), strict=True))
        and all(d["arms"][k]["ptx"] == d["ptx"][k] for k in order),
        "Wrong kernel provenance",
    )
    if git:
        ptx(revision, before)
        ptx(d["build"][ev.HERE.name]["kernel"]["commit"], after)


def summary(runs, *, order=ORDER):
    by = {k: [] for k in order}
    for run, tag in zip(runs, order + order[::-1], strict=True):
        ev.check(
            run["layout"] == tag and wide32.positive(run["ns"]), "Changed schedule"
        )
        by[tag].append(run)
    count = wide32.N * wide32.LIMIT
    result = {"tokens": count, "logits": count * ev.V}
    for t, items in by.items():
        times = [v["ns"] for v in items]
        first = [min(e["first_ns"] for e in v["events"]) for v in items]
        result[t] = {
            "tps": count * 2e9 / sum(times),
            "first_ms": median(first) / 1e6,
            "ns": times,
        }
    old, new = [result[k] for k in order]
    result["speedup"] = new["tps"] / old["tps"]
    result["pairs"] = [x / y for x, y in zip(old["ns"], new["ns"], strict=True)]
    return result


def target(d, source, git, sources, order):
    refs, prior, samples = source
    retrieval_check.provenance(d, refs[0], sources, git, builds=search_check.BUILDS)
    ev.check(
        d["status"] == [prior["verified"], samples["verified"]]
        and d["cache"] == refs[3]
        and d["settings"] == wide32.preset.ab.local.settings(wide32.wide.PROFILE)
        and d["traces"] == ev.fingerprint(refs[1]["traces"])
        and len({z["kernel"]["commit"] for z in d["build"].values()}) == 1
        and wide32.positive(d["peak"])
        and d["peak"] >= prior["prefill_bytes"]
        and d["width"] == wide32.N
        and d["limit"] == wide32.LIMIT
        and d["group"] == wide32.queue.GROUP
        and d["panels"] == wide32.queue.PANELS
        and set(d["arms"]) == set(order),
        "Invalid target or settings",
    )
    return prior["runs"][0]["serial"][: wide32.N]


def audit(d, source, git):
    rows = target(d, source, git, SOURCES, ORDER)
    samples = source[2]
    identities(d, git)
    for tag in ORDER:
        v = d["arms"][tag]
        wide32.arm(v, wide32.settings("p8-wide"))
        wide32.proof(rows, v["proof"])
    for run in d["runs"]:
        wide32.timing(rows, run)
    result = summary(d["runs"])
    result["micro"] = panels.check(d["projections"], samples)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "result.json"), inputs(a), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Stale predication report")
    print("Predicated half-warp stores", result)


if __name__ == "__main__":
    main()
