"""Verify the W4 vocabulary address comparison without any GPU dependencies."""

import argparse
import hashlib
import json
import subprocess
from itertools import permutations
from pathlib import Path
from statistics import median

import evidence as ev
import linked_int8_check as prior
import retrieval_check
import search_check
import summarize

OUT = prior.ROOT.parent / "indexed-head"
PTX = "torch-ext/gb10_qwen4_lowbit/device.ptx"
OLD = "aeff08ab990836376d3c1cc764183371ad2efb1a"
OLD_HASH = "848947d9c6026d060a5640e0a475d715bec10055c5e38bcd4f33eca8240b657d"
NEW_HASH = "0c42a7c7173533808139cbc1a2e31e10ef8413e403ea6c2a44a2db0bf7c5f3b8"
SOURCES = prior.sources("shared") | {
    "indexed_head_run.py",
    "indexed_head_check.py",
    "src/rows.rs",
    PTX,
}
MODES = ("split", "pointer", "index")
PANELS = ("normal", "edge")
COUNT = 128 * ev.V
WARMUP = 4


def previous():
    """Only execute the reviewed, hash-pinned PTX from this repository."""
    raw = subprocess.check_output(
        ["git", "show", f"{OLD}:kernels/{ev.HERE.name}/{PTX}"], cwd=ev.ROOT
    )
    ev.check(hashlib.sha256(raw).hexdigest() == OLD_HASH, "Invalid parent PTX")
    return raw


def order():
    return [list(row) for row in permutations(MODES)] * 4


def aggregate(panel):
    ev.sha(panel["input"])
    ev.sha(panel["reference"])
    hashes = {k: panel["reference"] for k in MODES}
    ev.check(panel["eager"] == panel["graph"] == hashes, "Changed BF16 score bits")
    rows = panel["runs"]
    ev.check(len(rows) == len(order()), "Missing timing")
    times = {k: [] for k in MODES}
    for samples, sequence in zip(rows, order(), strict=True):
        ev.check([v[0] for v in samples] == sequence, "Changed timing order")
        for k, v in samples:
            ev.check(type(v) in (int, float) and ev.finite(v) and v > 0, "Invalid time")
            times[k].append(v)
    med = {k: median(v) for k, v in times.items()}
    return {
        "median_ms": med,
        "speedup": {k: med[k] / med["index"] for k in MODES[:2]},
        "wins": {
            k: sum(a > b for a, b in zip(times[k], times["index"], strict=True))
            for k in MODES[:2]
        },
    }


def report(d, inputs, git):
    _, mtp = prior.control(inputs, git)
    retrieval_check.provenance(d, mtp, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["cache"] == mtp["source"]
        and d["previous"] == OLD_HASH
        and d["sources"][PTX] == NEW_HASH
        and d["warmup"] == WARMUP
        and d["elements"] == COUNT
        and d["keys"] == list(PANELS)
        and set(d["panels"]) == set(PANELS)
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1,
        "Wrong W3 checkpoint, code or workload",
    )
    if git:
        ev.check(
            summarize.historical(OLD, ev.HERE / PTX) == OLD_HASH,
            "Missing pointer control",
        )
    for key in ("input", "reference"):
        ev.check(
            len({d["panels"][p][key] for p in PANELS}) == len(PANELS), "Repeated panel"
        )
    return {k: aggregate(d["panels"][k]) for k in PANELS}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = report(ev.read(a.folder / "timing.json"), a.inputs, a.git)
    dst = a.folder / "summary.json"
    if a.write:
        with dst.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    ev.check(ev.read(dst) == result, "Changed indexed timings")
    print(result)
