"""Recompute per-layer and pooled nonlinear reconstruction comparisons offline."""

import argparse
import math
import re
from pathlib import Path

import expert_moments_check as parent
import summarize
from expert_moments_check import ev

OUT = ev.OUT.parent / "silu-moments"
ANCHORS = ("base", "joint", "joint_power")
CASES = (*ANCHORS, "silu", "silu3", "linear3")
SOURCES = (
    *parent.SOURCES,
    "silu_moments.py",
    "silu_moments_run.py",
    "silu_moments_check.py",
)
PIN = "5bcbbe439751a0960368f08cc174b19c73b769b0d598c6a5dcbc8d02ea22d750"


def read_anchor(folder, git):
    d = ev.read(folder / "sample.json")
    ev.check(
        d["verified"] == PIN
        and parent.report(d, git) == ev.read(folder / "summary.json"),
        "Different cyclic W3 panel",
    )
    return d


def sse(t):
    a, b, c = t
    return a + b - 2 * c


def terms(row, ref):
    a, b, c = row
    ev.check(
        all(ev.finite(t) and t > 0 for t in row) and a == ref and c * c <= a * b,
        "Invalid projected moments",
    )


def audit(row, anchor):
    cases = row["cases"]
    lo, mid, hi = row["sigma"]
    ev.check(
        row["layer"] == anchor["layer"]
        and row["expert"] == anchor["expert"]
        and set(cases) == set(CASES)
        and all(ev.finite(v) for v in (lo, mid, hi))
        and 0 < lo <= mid <= hi,
        "Wrong expert panel or scale",
    )
    for k, d in cases.items():
        for key in ("terms", "coarse"):
            terms(d[key], cases["base"][key][0])
        a, b, _ = d["terms"]
        ev.check(
            ev.finite(d["abs_energy"])
            and abs(a - b) <= d["abs_energy"] + 1e-9 * a <= a + b + 1e-8 * a,
            "Wrong energy deviation",
        )
        for key in ("scale", "column", "down"):
            ev.sha(d[key])
            if k in ANCHORS:
                ev.check(
                    d[key] == anchor["cases"][k][key], "Different W3 scale or output"
                )
        for name, size in (("scale", 8192), ("column", 512)):
            n = d[name + "_changes"]
            ev.check(
                type(n) is int
                and 0 <= n <= size
                and (n == 0) == (d[name] == cases["base"][name]),
                "Wrong FP16 factor count",
            )
    ev.check(
        sse(cases["silu3"]["coarse"])
        <= sse(cases["silu"]["coarse"]) + 1.0e-12 * cases["base"]["coarse"][0]
        and sse(cases["silu"]["coarse"])
        <= sse(cases["base"]["coarse"]) + 1.0e-12 * cases["base"]["coarse"][0],
        "Nonmonotone block updates",
    )


def compare(rows, case, ref):
    x = [sse(r["cases"][case]["terms"]) for r in rows]
    y = [sse(r["cases"][ref]["terms"]) for r in rows]
    return {
        "gain": 1 - math.fsum(x) / math.fsum(y),
        "wins": sum(a < b for a, b in zip(x, y, strict=True)),
        "same": sum(a == b for a, b in zip(x, y, strict=True)),
    }


def report(d, anchor, git):
    ev.check(
        d["verified"] == ev.fingerprint({k: x for k, x in d.items() if k != "verified"})
        and re.fullmatch("[a-f0-9]{40}", d["commit"])
        and d["parent"] == anchor["verified"] == PIN
        and d["cache"] == anchor["cache"]
        and d["revision"] == ev.REVISION
        and d["torch"] == anchor["torch"]
        and set(d["source"]) == set(SOURCES)
        and d["fit"] == [16, 64]
        and d["score"] == [32, 112],
        "Changed source or execution",
    )
    for k, h in d["source"].items():
        ev.sha(h)
        if git:
            ev.check(
                summarize.historical(d["commit"], ev.HERE / k) == h, "Different code"
            )
    rows = d["rows"]
    ev.check(len(rows) == 40, "Incomplete panel")
    for row, ref in zip(rows, anchor["rows"], strict=True):
        audit(row, ref)
    out = {
        "min_sigma": min(r["sigma"][0] for r in rows),
        "max_sigma": max(r["sigma"][2] for r in rows),
        "cases": {},
    }
    for k in CASES:
        v = [r["cases"][k] for r in rows]
        total = list(map(math.fsum, zip(*(q["terms"] for q in v), strict=True)))
        out["cases"][k] = {
            "sse": sse(total) / total[0],
            "power": total[1] / total[0],
            "abs_energy": math.fsum(q["abs_energy"] for q in v) / total[0],
            "degree_gap": max(
                abs(sse(q["terms"]) / q["terms"][0] - sse(q["coarse"]) / q["coarse"][0])
                for q in v
            ),
            "compare": {
                ref: compare(rows, k, ref)
                for ref in ("base", "joint", "silu", "linear3")
            },
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--panels", type=Path, default=parent.OUT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    d = report(ev.read(a.folder / "sample.json"), read_anchor(a.panels, a.git), a.git)
    ev.check(d == ev.read(a.folder / "summary.json"), "Wrong nonlinear summary")
    for k, row in d["cases"].items():
        print(k, row["sse"], row["degree_gap"], row["compare"]["joint"])
