"""Check router-conditioned calibration-free W3 diagnostics without Torch."""

import argparse
import math
import re
from pathlib import Path

import silu_moments_check as parent
import summarize
from silu_moments_check import ev, read_anchor, sse

OUT = ev.OUT.parent / "router-moments"
DRAWS = 16384
REPEATS = 2
ANCHORS = ("base", "joint")
CASES = (*ANCHORS, "routed")
SOURCES = (
    *parent.SOURCES,
    "router_moments.py",
    "router_moments_run.py",
    "router_moments_check.py",
)
VIEWS = ("unconditional", "selected", "weighted")


def seed(i, k):
    return 20261112 + 10 * i + k


def policy():
    return {
        "experts": 256,
        "k": 8,
        "draws": DRAWS,
        "rounds": REPEATS,
        "uniform_stride": 32,
        "dtype": "float32",
        "model": "independent Gaussian competitors",
        "quadrature": 4800,
        "validation": "Gaussian input, original router and SiLU",
    }


def verify_moments(ratio):
    # Independent refinement with a binomial recurrence. In the extreme
    # lower tail even the complete probability is below 1e-300.
    vals = []
    for j in range(-4800, 4800):
        z = (j + 0.5) / 400
        p = 0.5 * math.erfc(ratio * z / math.sqrt(2.0))
        q = 0.5 * math.erfc(-ratio * z / math.sqrt(2.0))
        b = q**255
        if not b:
            continue
        total = b
        for i in range(1, 8):
            b = b * (256 - i) / i * p / q
            total += b
        vals.append((z * z, math.exp(-0.5 * z * z) * total))
    norm = math.fsum(b for _, b in vals)
    return (
        norm / (400 * math.sqrt(2 * math.pi)),
        math.fsum(a * b for a, b in vals) / norm,
        math.fsum(a * a * b for a, b in vals) / norm,
    )


def vector(t, selected):
    ev.check(
        len(t) == 3
        and all(ev.finite(x) and x >= 0 for x in t)
        and t[0] > 0
        and ((t[1] >= t[2] > 0) if selected else (t[1] == t[2] == 0)),
        "Invalid empirical energy",
    )


def audit(row, anchor):
    i = row["layer"]
    ev.check(
        i == anchor["layer"]
        and row["expert"] == anchor["expert"]
        and set(row["cases"]) == set(CASES)
        and ev.finite(row["ratio"])
        and 0.25 <= row["ratio"] <= 4,
        "Wrong anchor",
    )
    ev.sha(row["router"])
    ev.check(
        all(
            ev.finite(b) and math.isclose(a, b, rel_tol=1.0e-10)
            for a, b in zip(verify_moments(row["ratio"]), row["model"], strict=True)
        ),
        "Inconsistent top-k probabilities",
    )
    terms = row["cases"]["base"]["terms"]
    for key, v in row["cases"].items():
        parent.terms(v["terms"], terms[0])
        for tag in ("down", "column", "scale"):
            ev.sha(v[tag])
            if key in ANCHORS:
                ev.check(v[tag] == anchor["cases"][key][tag], "Changed control weights")
    obs = row["observations"]
    ev.check(
        len(obs) == REPEATS and len({v["input"] for v in obs}) == REPEATS,
        "Missing independent draw",
    )
    for k, d in enumerate(obs):
        ev.sha(d["input"])
        ev.sha(d["routes"])
        n = d["count"]
        ev.check(
            d["seed"] == seed(i, k)
            and type(n) is int
            and 0 <= n <= DRAWS
            and set(d["errors"]) == set(CASES),
            "Invalid validation protocol",
        )
        vector(d["energy"], n)
        for e in d["errors"].values():
            vector(e, n)


def compare(errors, energy):
    prior = errors["joint"]
    conditional = errors["routed"]

    def reduce(a, b):
        return 1 - math.fsum(a) / math.fsum(b)

    return {
        "relative_sse": {
            k: math.fsum(v) / math.fsum(energy) for k, v in errors.items()
        },
        "gain_from_base": reduce(conditional, errors["base"]),
        "gain_from_joint": reduce(conditional, prior),
        "wins": sum(a < b for a, b in zip(conditional, prior, strict=True)),
        "losses": sum(a > b for a, b in zip(conditional, prior, strict=True)),
    }


def metrics(rows, which):
    obs = [[r["observations"][k] for k in which] for r in rows]
    counts = [sum(o["count"] for o in group) for group in obs]
    out = {
        "total_selected": sum(counts),
        "min_selected": min(counts),
        "max_selected": max(counts),
    }
    for j, name in enumerate(VIEWS):
        energy = [math.fsum(o["energy"][j] for o in group) for group in obs]
        errors = {
            k: [math.fsum(o["errors"][k][j] for o in group) for group in obs]
            for k in CASES
        }
        out[name] = compare(errors, energy)
    return out


def report(d, anchor, git):
    ev.check(
        d["verified"] == ev.fingerprint({k: x for k, x in d.items() if k != "verified"})
        and re.fullmatch("[a-f0-9]{40}", d["commit"])
        and d["parent"] == anchor["verified"] == parent.PIN
        and d["cache"] == anchor["cache"]
        and d["revision"] == ev.REVISION
        and d["torch"] == anchor["torch"]
        and set(d["source"]) == set(SOURCES)
        and d["protocol"] == policy(),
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
    errors = {k: [sse(row["cases"][k]["terms"]) for row in rows] for k in CASES}
    true = [row["cases"]["base"]["terms"][0] for row in rows]
    predicted = [row["model"][0] for row in rows]
    observed = [
        sum(d["count"] for d in r["observations"]) / (DRAWS * REPEATS) for r in rows
    ]

    def mae(a, b):
        return math.fsum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)

    return {
        "surrogate": compare(errors, true),
        "rounds": [metrics(rows, [k]) for k in range(REPEATS)],
        "combined": metrics(rows, range(REPEATS)),
        "probability_mae": mae(predicted, observed),
        "uniform_mae": mae([8 / 256] * 40, observed),
        "min_probability": min(predicted),
        "max_probability": max(predicted),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--panels", type=Path, default=parent.parent.OUT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    d = report(ev.read(a.folder / "sample.json"), read_anchor(a.panels, a.git), a.git)
    ev.check(d == ev.read(a.folder / "summary.json"), "Wrong conditional summary")
    for k in VIEWS:
        print(k, d["combined"][k])
