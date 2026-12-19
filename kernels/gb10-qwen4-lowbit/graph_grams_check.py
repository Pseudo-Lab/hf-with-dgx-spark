"""Audit matched GB10 BF16 runs with and without host graph page requests."""

import argparse
import json
from pathlib import Path

import evidence as ev
import gram_pages_check as pages
import linked_dense_check as link
import linked_int8_check as routes
import retrieval_check
import search_check
import spark_profile_check as profiles

SOURCES = link.SOURCES | {
    "linked_int8_check.py",
    "spark_profile.py",
    "spark_profile_check.py",
    "graph_grams_run.py",
    "graph_grams_check.py",
    "gram_pages_run.py",
    "gram_pages_check.py",
}
ORDER = (None, "recent", "recent", None)
VISITS = ("first", "repeat")
ROOT = link.ROOT.parent / "graph-grams"


def policy(mode):
    keys = (
        "profile",
        "temperature",
        "capacity",
        "settings",
        "bits",
        "window",
        "draft",
        "prompts",
    )
    cfg = link.policy()
    return {k: cfg[k] for k in keys} | {
        "periodic": True,
        "qsa_bands": [2560, 5632, 9216],
        "linked_rows": "fused",
        "linked_shared": True,
        "reuse_preflight": True,
        "graph_grams": mode,
        "prefetch_grams": False,
    }


def telemetry(data, mode):
    keys = {
        "lookups",
        "requests",
        "pages",
        "accepted",
        "partial_or_failed",
        "major",
        "read_bytes",
    }
    ev.check(
        data.keys() == keys and all(type(v) is int and v >= 0 for v in data.values()),
        "Invalid host counters",
    )
    ops = data["requests"]
    pages = data["pages"]
    ev.check(
        data["lookups"] >= ops >= data["partial_or_failed"]
        and ops <= pages <= 512 * ops
        and data["accepted"] <= pages
        and (data["accepted"] == pages) == (not data["partial_or_failed"])
        and (data["lookups"] > 0) == (mode == "recent"),
        "Inconsistent read-ahead observations",
    )
    return data


def verify_row(row, k, gold, ref, mode):
    n = gold["tokens"]
    stamp = ref["checks"]["paired"]["events"][k]
    ev.check(
        row["case"] == k
        and row["output"] == gold["output"]
        and row["cache"] == ev.fingerprint(gold["cache"])
        and all(
            ev.fingerprint(row[name]) == ev.fingerprint(stamp[name])
            for name in ("history", "periodic", "widths")
        ),
        "Changed timed generation or draft history",
    )
    route = {
        "history": ref["route"][k]["history"],
        "cycles": ref["route"][k]["cycles"],
        "paired": row["paired"],
        "groups": row["groups"],
    }
    if k == "struct":
        groups = routes.routes(
            route, stamp, link.speed.bench.LENGTHS[k], n, cross=True, bands=True
        )["groups128"]
    else:
        ev.check(
            row["paired"] == row["groups"] == []
            and all(int(x) < 32 for x in row["widths"]),
            "Unexpected linked block",
        )
        groups = {}
    return link.speed.rates(row, n, k) | {
        "io": telemetry(row["io"], mode),
        "groups": groups,
    }


def audit(d, i, ref, git):
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    pages.private_files(d["before"], i)
    mode = ORDER[i]
    ev.check(
        d["reference"] == ref["verified"]
        and d["fixtures"] == ref["fixtures"]
        and d["target"] == ref["target"]
        and ev.fingerprint(d["config"]) == ev.fingerprint(policy(mode))
        and ev.fingerprint(d["proof"]) == ev.fingerprint(ref["proof"])
        and type(d["peak"]) is int
        and d["peak"] > 0,
        "Changed model, profile or exact traces",
    )
    ev.check(set(d["visits"]) == set(VISITS), "Expected both visits")
    result = {}
    for visit in VISITS:
        rows = d["visits"][visit]
        ev.check([r["case"] for r in rows] == list(link.CASES), "Changed request order")
        result[visit] = {
            k: verify_row(row, k, d["proof"][k], ref, mode)
            for row, k in zip(rows, link.CASES, strict=True)
        }
    if mode:
        ev.check(
            sum(r["io"]["accepted"] for r in result["first"].values()) > 0,
            "No accepted page advice in first pass",
        )
    return result


def summary(rows, ref):
    ev.check(len(rows) == len(ORDER), "Expected four independent workers")
    info = {}
    for visit in VISITS:
        info[visit] = {}
        for k in (*link.CASES, "all"):
            cases = link.CASES if k == "all" else (k,)
            n = sum(ref["proof"][j]["tokens"] for j in cases)
            by = [sum(w[visit][j]["ms"] for j in cases) for w in rows]
            a, b = by[0] + by[3], by[1] + by[2]
            info[visit][k] = {
                "tokens": n,
                "ms": by,
                "off_tps": 2000 * n / a,
                "recent_tps": 2000 * n / b,
                "speedup": a / b,
                "pairs": [by[0] / by[1], by[3] / by[2]],
            }
    return {"workers": rows, "aggregate": info}


def report(folder, inputs, git):
    ref = profiles.gold(inputs, "bf16")
    data = [ev.read(folder / f"{i}.json") for i in range(len(ORDER))]
    ev.check(
        all(
            d["build"] == data[0]["build"] and d["sources"] == data[0]["sources"]
            for d in data
        ),
        "Mixed builds",
    )
    return summary([audit(d, i, ref, git) for i, d in enumerate(data)], ref)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    p.add_argument("--inputs", type=Path, default=ROOT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = report(a.folder, a.inputs, a.git)
    raw = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Stale graph read-ahead summary")
    for visit, row in data["aggregate"].items():
        print(visit, row["all"])
