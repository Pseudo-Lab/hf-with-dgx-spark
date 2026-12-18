"""Confirm both CLI conversion paths on independent fresh processes."""

import argparse
import json
from pathlib import Path

import evidence as ev
import mixed_decode_check as mixed
import retrieval_check
import search_check
import table_fit_check as tables

OUT = ev.OUT.parent / "expert-fit"
SOURCES = mixed.SOURCES | {
    "expert_fit_check.py",
    "expert_fit_run.py",
    "expert_payload.py",
    "table_fit_check.py",
}
ORDERS = {"expert4": "ABBA", "expert35": "BAAB"}


def expected(batches, arm):
    ev.check(
        type(batches) is int and batches > 0 and arm in ("A", "B"),
        "Bad batch count or arm",
    )
    if arm == "A":
        return {}
    # Two unsigned calibration-independent dry runs for PLE, one for experts.
    chunks = (tables.BLOCK + tables.CHUNK - 1) // tables.CHUNK
    fit = 8 * batches + 2 * 2 * ((26 + 7) // 8)
    return {
        "survivor_cyc3": fit,
        "panel_fit3": fit,
        "panel_rank3": 4 * batches,
        "survivor_ple3": 4 * (128 * chunks + 2),
    }


def payload(info, ref):
    stamp = info["tensors"]
    ev.sha(stamp["sha256"])
    ev.check(
        info["cache"] == ref["cache"]
        and stamp["bytes"] == ref["portable_bytes"]
        and type(stamp["n"]) is int
        and stamp["n"] > 0,
        "Missing original file reference",
    )
    return stamp


def verify(d, profile, index, control, info, git):
    refs, native, _, ref = control
    name = ORDERS[profile][index]
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    counts = refs["plans"]["plans"][profile]["stats"]["p4_counts"]
    batches = sum((256 - n + 7) // 8 for n in counts)
    ev.check(
        d["profile"] == profile
        and type(d["index"]) is int
        and d["index"] == index
        and d["arm"] == name
        and d["order"] == ORDERS[profile]
        and d["control"] == ref["verified"]
        and d["mask"] == ref["mask"]
        and d["tensor_digest"] == payload(info, ref)
        and d["restored"] == d["after"] == ref["restored"]
        and d["layers"] == 40
        and d["traces"] == native["traces"]
        and d["settings"] == ref["run"]["model"]["settings"]
        and d["policy"] == ref["run"]["policy"]
        and d["graphs"] == mixed.calls(counts, "unrolled")
        and d["calls"] == expected(batches, name)
        and all(type(n) is int for n in d["calls"].values())
        and d["reserved"] >= d["allocated"] >= ref["portable_bytes"]
        and all(type(d[k]) is int and d[k] > 0 for k in ("ns", "reserved", "allocated"))
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1,
        "Invalid conversion evidence",
    )


def paired(rows, order):
    ev.check(
        order in ORDERS.values()
        and "".join(r["arm"] for r in rows) == order
        and len(rows) == 4
        and all(type(r["ns"]) is int and r["ns"] > 0 for r in rows),
        "Incomplete crossover",
    )

    def one(pair):
        a, b = [sum(r["ns"] for r in pair if r["arm"] == arm) for arm in "AB"]
        return {
            "base_ns": a,
            "rust_ns": b,
            "speedup": a / b,
            "saved_ns": a - b,
        }

    return {
        "combined": one(rows),
        "pairs": [one(rows[:2]), one(rows[2:])],
        "peak_allocated": {
            arm: max(r["allocated"] for r in rows if r["arm"] == arm) for arm in "AB"
        },
        "peak_reserved": {
            arm: max(r["reserved"] for r in rows if r["arm"] == arm) for arm in "AB"
        },
    }


def audit(root, folder, git):
    results = {}
    builds = set()
    for p, order in ORDERS.items():
        control = mixed.reference(root, p, git)
        info = ev.read(folder / "reference" / (p + ".json"))
        rows = []
        for i, _ in enumerate(order):
            d = ev.read(folder / p / f"{i}.json")
            verify(d, p, i, control, info, git)
            builds.add(ev.fingerprint(d["build"]))
            rows.append(d)
        results[p] = paired(rows, order)
    ev.check(len(builds) == 1, "Changed build")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=OUT)
    cli.add_argument("--inputs", type=Path, default=OUT.parent)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    a = cli.parse_args()
    result = audit(a.inputs, a.folder, a.git)
    raw = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    target = a.folder / "summary.json"
    if a.write:
        target.write_text(raw)
    ev.check(target.read_text() == raw, "Inconsistent timing summary")
    for profile, report in result.items():
        print(profile, report["combined"])
