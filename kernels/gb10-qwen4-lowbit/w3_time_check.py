"""Rebuild the W3 CUDA cost table and account for every committed step."""

import argparse
import csv
import io
import re
from pathlib import Path

import evidence as ev
import kernel_time_check as base
import w3_check

OUT = ev.OUT.parent / "w3-time"
SOURCES = (
    *base.SOURCES,
    "w3_time.py",
    "w3_time_check.py",
    "w3_check.py",
    "h16_answers_check.py",
)
KERNEL_REV = "f4959be5b86949a9d1ee36b46300f51716bced7f"


def args(p):
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--pair", type=Path, default=ev.OUT.parent / "parity-model")
    p.add_argument("--prior", type=Path, default=ev.OUT.parent / "h16-answers")


def reference(a, git):
    control, _, _ = w3_check.prior(a.prior, a.pair, a.records, git)
    ev.check(control["profile"] == "ring-mid", "Use cyclic W3")
    return control


def environment(env, control, git):
    base.environment(env, control, git, sources=SOURCES, kernel_rev=KERNEL_REV)


def coverage(counts, expected, width):
    steps = expected.total()
    for tag, repeat, minimum in (
        ("sq_2048_", 30, 1),
        ("sq_4096_", 40, 4),
        ("gate_kv_d", 50, 1),
    ):
        seen = {k: v for k, v in counts.items() if k.startswith(tag)}
        wanted = {f"{tag}{d}": repeat * n for d, n in expected.items() if d >= minimum}
        ev.check(seen == wanted, "Unexpected " + tag + " coverage")
    small = sum(n for d, n in expected.items() if d < 4)
    # Q and the vocabulary head switch at six *real* positions.
    # The INT8 joint path can already use width six on a five-row tail.
    six = width.count(5)
    narrow = steps - six - expected.get(8, 0)
    ev.check(
        counts["_product"] == 40 * small + 10 * narrow
        and counts["_project"] == narrow
        and counts["project8_k2048_d6"] == 10 * six
        and counts["project8_k2048_d8"] == 10 * expected.get(8, 0)
        and counts["project4_k2048_d6"] == six
        and counts["project4_k2048_d8x2"] == expected.get(8, 0),
        "Incorrect query, output or vocabulary projection counts",
    )
    ev.check(
        counts["w3_up"] == counts["w3_down"] == 40 * steps
        and counts["delta_ab"] == counts["_single"] == 30 * steps
        and counts["_hcproj"] == 162 * steps,
        "Incomplete Qwen4 decode",
    )


def family(name):
    if name in ("w3_up", "w3_down", "_single", "_hcproj", "delta_ab", "_project"):
        return name
    if re.fullmatch("sq_(2048|4096)_[0-9]+", name):
        return name.rsplit("_", 1)[0]
    if name in ("_product", "rank256_1"):
        return name
    if name.startswith("project8_k2048_d"):
        return "query_w8"
    if name.startswith("gate_kv_d"):
        return "gate_kv"
    if name.startswith("project4_k2048_d"):
        return "head_w4"
    return "other"


def check(d, control, git):
    ev.check(
        d["verified"] == ev.fingerprint({k: v for k, v in d.items() if k != "verified"})
        and d["cache"] == control["cache"]["sha256"]
        and d["profiles"].keys() == {"mtp7", "greedy"},
        "Changed W3 profile",
    )
    environment(d["env"], control, git)
    rows = []
    for tag, profile in d["profiles"].items():
        ev.check(
            profile["trace"] == ev.fingerprint(control["traces"])
            and profile["cases"].keys()
            == control["traces"].keys()
            == {"short", "code"},
            "Changed controls",
        )
        for name, case in profile["cases"].items():
            plan = case["decisions"]
            sizes = base.trajectory(plan, tag == "mtp7")
            for phase in ("prefill", "decode"):
                ids = control["traces"][name]["output"]
                counts, groups = base.counters(case[phase], plan, ids, family)
                if phase == "decode":
                    coverage(counts, sizes, plan[0])
                else:
                    ev.check(
                        # Both gated RMS (30) and grouped singleton experts
                        # (40 up, 40 down) launch a kernel named _single.
                        # Groups of 2..8 also use the W3 MMA path.
                        counts["_single"] == 30 + 2 * 40
                        and counts["_blocks8"] == 2 * 40
                        and counts["_jobs"] == 40
                        and counts["w3_up"] == counts["w3_down"] == 40,
                        "Incorrect prefill",
                    )
                total = groups.total()
                for key, t in groups.most_common():
                    rows.append(
                        {
                            "method": tag,
                            "case": name,
                            "phase": phase,
                            "target_steps": sizes.total() if phase == "decode" else 1,
                            "total_calls": counts.total(),
                            "total_ms": round(total / 1e6, 6),
                            "family": key,
                            "calls": sum(
                                v for k, v in counts.items() if family(k) == key
                            ),
                            "ms": round(t / 1e6, 6),
                            "share_pct": round(100 * t / total, 4),
                        }
                    )
    return rows


def report(a):
    data = ev.read(a.folder / "time.json")
    rows = check(data, reference(a, a.git), a.git)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    dst = a.folder / "summary.csv"
    if a.write:
        dst.write_bytes(buf.getvalue().encode())
    ev.check(dst.read_bytes() == buf.getvalue().encode(), "Stale W3 times")
    print("Verified 8 CUDA windows", data["verified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    report(p.parse_args())
