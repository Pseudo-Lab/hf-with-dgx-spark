"""Validate live-token DeltaNet timing against the mixed-prompt W3/BF16 cohort."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import ragged_cohort_check as previous
import retrieval_check
import search_check
from evidence import check

OUT = previous.OUT.with_name("flat-cohort")
SOURCE = previous.SOURCE | {"flat_cohort_check.py", "flat_cohort_run.py"}
MODES = ("ragged4", "flat4", "ragged8", "flat8")
PHASES = ("prefill", "delta")
PROFILES = previous.http.PROFILES


def reference(root, profile, git):
    old = previous.reference(root, profile, git)
    record = ev.read(root / "ragged-cohort" / (profile + ".json"))
    check(
        previous.audit(record, old, git)
        == ev.read(root / "ragged-cohort" / "summary.json")[profile],
        "Changed independent control",
    )
    # The loader also needs the digest of the W3 file. Keep it separate
    # from the prior mixed-prompt report and its signed-off fields.
    return {
        "weights": old["weights"],
        "prior": record,
        **{k: record[k] for k in ("config", "graph", "verified", "serial")},
    }


def plan(profile, mode):
    check(mode in MODES and profile in PROFILES, "Invalid compact scan")
    prefix = "" if profile == previous.http.slots.W3 else "bf16-"
    return int(mode[-1]), prefix + mode[:-1]


def jobs(mode):
    calls = previous.jobs("ragged" + mode[-1])
    if mode.startswith("flat"):
        calls["prompt_flat"] = calls.pop("prompt_rows")
    return calls


def order():
    # Two cases, each policy starts equally often at each width. Keep
    # instrumented, per-layer CUDA events out of the wall-clock runs.
    rows = []
    for i in range(8):
        for idx in (i % 2, 1 - i % 2):
            modes = (
                ("ragged", "flat") if (i // 2 + idx) % 2 == 0 else ("flat", "ragged")
            )
            for width in (4, 8) if (i + idx) % 2 == 0 else (8, 4):
                rows.extend((m + str(width), idx) for m in modes)
    return rows


def times(trials, phase):
    check(
        phase in PHASES and len(trials) == len(order()),
        "Incomplete prompt measurements",
    )
    groups = {m: [] for m in MODES}
    for row, (mode, idx) in zip(trials, order(), strict=True):
        check(
            row["mode"] == mode and type(row["order"]) is int and row["order"] == idx,
            "Trial order changed",
        )
        if phase == "prefill":
            check(
                set(row) == {"mode", "order", "ns"}
                and type(row["ns"]) is int
                and 0 < row["ns"] < 60 * 10**9,
                "Bad wall clock",
            )
            ms = row["ns"] / 1e6
        else:
            values = row["ms"]
            check(
                set(row) == {"mode", "order", "ms"}
                and len(values) == 30 * 8 // int(mode[-1])
                and all(ev.finite(x) and 0 < x < 2000 for x in values),
                "Wrong DeltaNet clocks",
            )
            ms = sum(values)
        groups[mode].append(ms)
    out = {}
    for width in ("4", "8"):
        base, candidate = (groups[m + width] for m in ("ragged", "flat"))
        ratios = [x / y for x, y in zip(base, candidate, strict=True)]
        out[width] = {
            "ragged_ms": median(base),
            "flat_ms": median(candidate),
            "ratios": ratios,
            "pairs": len(ratios),
            "wins": sum(x > 1 for x in ratios),
            "median_speed": median(ratios),
            "pooled_speed": sum(base) / sum(candidate),
        }
    return out


def audit(d, parent, git):
    old = parent["prior"]
    retrieval_check.provenance(d, old, SOURCE, git, builds=search_check.BUILDS)
    check(
        d["profile"] == old["profile"]
        and d["parent"] == old["verified"]
        and d["config"] == old["config"]
        and d["graph"] == old["graph"]
        and ev.fingerprint(d["serial"]) == ev.fingerprint(old["serial"])
        and not d["requests"]
        and type(d["peak"]) is int
        and 0 < d["peak"] < 95 << 30
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and all(d["sources"][k] == v for k, v in old["sources"].items()),
        "Unexpected prompt control",
    )
    controls = previous.verify_checks(old)
    check(len(d["checked"]) == 2 * len(MODES), "Missing output comparisons")
    for row, (mode, idx) in zip(
        d["checked"], ((m, i) for m in MODES for i in (0, 1)), strict=True
    ):
        expected = controls["runs"][idx]
        check(
            row["mode"] == mode
            and type(row["order"]) is int
            and row["order"] == idx
            and row["proof"] == ev.fingerprint(expected)
            and row["commits"] == expected["commits"]
            and row["calls"] == jobs(mode)
            and all(type(x) is int for x in row["calls"].values()),
            "Changed routing or generation",
        )
    return {
        "parent": d["parent"],
        "record": d["verified"],
        "tokens_per_mode": 2 * 8 * previous.N,
        "logits_per_mode": 2 * 8 * previous.N * ev.V,
        **{p: times(d[p], p) for p in PHASES},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    results = {
        k: audit(
            ev.read(a.folder / (k + ".json")), reference(a.inputs, k, a.git), a.git
        )
        for k in PROFILES
    }
    target = a.folder / "summary.json"
    if a.write:
        with target.open("x") as w:
            json.dump(results, w, indent=2, allow_nan=False)
            w.write("\n")
    check(results == ev.read(target), "Changed live-token summary")
    print(results)
