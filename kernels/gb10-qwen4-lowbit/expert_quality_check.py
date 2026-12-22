"""Check each W3 factor installation and paired Basalt estimates offline."""

import argparse
import json
import random
from functools import lru_cache
from pathlib import Path

import basalt_quality_check as q
import expert_factors_check as fit
import retrieval_check
import search_check
from expert_factors_check import ev

PROFILES = ("ring-mid", *fit.MODES)
FOLDER = ev.OUT.parent / "expert-quality"
LOADERS = {
    "expert_factors_check.py",
    "expert_moments_check.py",
    "role_axis_check.py",
    "expert_factors_apply.py",
    "cyclic_weights.py",
    "expert_quality_check.py",
}
SOURCES = q.SOURCES | LOADERS | {"expert_quality_run.py"}


@lru_cache(maxsize=2)
def controls(inputs, git):
    d = fit.read(inputs, git)
    sample = ev.read(inputs / "expert-moments" / "sample.json")
    return d, sample["rows"]


def install(proof, mode, inputs, git):
    d, rows = controls(inputs, git)
    ev.check(mode in PROFILES, "Unknown variant")
    key = "base" if mode == PROFILES[0] else mode
    expected = [
        [r["cases"]["base"]["down"], r["cases"][key]["down"], r["up"]] for r in rows
    ]
    ev.check(
        proof
        == {
            "cache": d["cache"],
            "factors": d["verified"],
            "bytes": 24907762936,
            "proof": expected,
            "mode": mode,
        },
        "Different bytes on device",
    )


@lru_cache(maxsize=2)
def baseline(inputs, git):
    old = ev.read(inputs / "basalt-quality" / "ring-mid.json")
    q.audit(old, inputs, "ring-mid", git)
    ev.check(
        old["verified"]
        == "7c1aa7b8adfa9f513e934e271cc7ffbb1f07b535ffa173c175bc66afcf0b5b8c",
        "Changed baseline",
    )
    return old


def audit(d, inputs, profile, git):
    ref, source, _ = q.target(inputs, "ring-mid", git)
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    install(d["installation"], profile, inputs, git)
    ev.check(
        d["profile"] == profile
        and d["installation"]["cache"] == source
        and d["suite"] == q.suite.META
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and 0 < d["peak"] < 100 * 2**30,
        "Wrong benchmark",
    )
    rows = d["scores"]
    q.reference(rows)
    for row in rows:
        q.validate_row(row, "ring-mid")
    old = baseline(inputs, git)
    if profile == PROFILES[0]:
        ev.check(rows == old["scores"], "Control differs across builds")
    else:
        ev.check(
            any(
                a["bf16"] != b["bf16"] for a, b in zip(rows, old["scores"], strict=True)
            ),
            "No effect",
        )


def paired(points):
    """Paired bootstrap with whole conversations as the unit of resampling."""
    rng = random.Random(875)
    n = len(points[0])
    deltas = [{} for _ in points[1:]]
    for _ in range(q.SAMPLES):
        chosen = rng.choices(range(n), k=n)
        runs = [
            q.metrics([sum(col) for col in zip(*(p[i] for i in chosen), strict=True)])
            for p in points
        ]
        for k, r in enumerate(runs[1:]):
            for field, value in r.items():
                deltas[k].setdefault(field, []).append(value - runs[0][field])
    return [{k: q.quantiles(vals) for k, vals in row.items()} for row in deltas]


def report(data):
    ev.check(
        all(
            d["build"] == data[0]["build"] and d["sources"] == data[0]["sources"]
            for d in data
        ),
        "Mixed builds",
    )
    rows = [d["scores"] for d in data]
    totals = [q.aggregate(v) for v in rows]
    changed = [
        sum(x["bf16"] != y["bf16"] for x, y in zip(rs, rows[0], strict=True))
        for rs in rows
    ]
    metrics = q.metrics(q.totals(rows[0]))
    intervals = paired([[q.totals([r]) for r in v] for v in rows])
    diff = [
        {k: {"point": t[k] - totals[0][k], "interval": d[k]} for k in metrics}
        for t, d in zip(totals[1:], intervals, strict=True)
    ]
    return {
        k: {"summary": t, "changed": c, "delta": d}
        for k, t, c, d in zip(PROFILES, totals, changed, [None, *diff], strict=True)
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--only", choices=PROFILES)
    a = p.parse_args()
    data = []
    for k in [a.only] if a.only else PROFILES:
        d = ev.read(a.folder / (k + ".json"))
        audit(d, a.inputs, k, a.git)
        print(k, q.aggregate(d["scores"]))
        data.append(d)
    if not a.only:
        result = report(data)
        path = a.folder / "summary.json"
        if a.write:
            with path.open("x") as f:
                json.dump(result, f, indent=2, allow_nan=False)
                f.write("\n")
        ev.check(ev.read(path) == result, "Wrong paired summary")
