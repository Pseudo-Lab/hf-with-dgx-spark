"""Validate combined draft projection timings against cached serial and HTTP proofs."""

import argparse
import json
from pathlib import Path
from statistics import median

import cohort_check as http
import evidence as ev
import retrieval_check
import search_check

base = http.base
OUT = http.OUT.with_name("mtp-projections")
SOURCE = http.SOURCE | {"cohort_projection_check.py", "cohort_projection_run.py"}
MODES = ("separate", "qo", "routes")
ORDER = MODES + MODES[::-1]


def switches(mode):
    ev.check(mode in MODES, "Unknown ablation")
    return {"shared_qo": mode != "separate", "shared_routes": mode == "routes"}


def inputs(a, profile, cell):
    release, anchor = http.anchors(a, profile)
    prev = ev.read(a.http / http.filename(profile, cell[0]))
    http.audit(prev, a, profile, cell, release, anchor)
    reference = next(p for p in prev["passes"] if p["mode"] == "mtp")
    return (
        release,
        anchor,
        prev["verified"],
        {r["name"]: r["commits"] for r in reference["runs"]},
    )


def sample(item, proof, commits, *, instrumented):
    ev.check(
        item["outputs"] == [q["output"] for q in proof] and item["commits"] == commits,
        "Different output or per-slot acceptance",
    )
    times = item["events"]
    if instrumented:
        ev.check(
            isinstance(times, list)
            and len(times) == len(commits)
            and all(base.integer(t) for t in times)
            and item["first"] is None
            and item["wall"] is None,
            "Expected one event interval per verification",
        )
        return sum(times) / len(times) / 1e6
    ev.check(
        times is None
        and base.integer(item["first"])
        and base.integer(item["wall"])
        and item["first"] < item["wall"],
        "Invalid timing boundary",
    )
    tokens = sum(q["tokens"] for q in proof)
    return {
        "first_ms": item["first"] / 1e6,
        "aggregate_tps": tokens * 1e9 / item["wall"],
        "decode_tps": (tokens - len(proof)) * 1e9 / (item["wall"] - item["first"]),
    }


def summarize(passes, cell, profile, proof, commits):
    n = cell[0]
    names = base.names(cell)
    ev.check([p["mode"] for p in passes] == list(ORDER), "Expected mirrored order")
    samples = {mode: [] for mode in MODES}
    events = {mode: [] for mode in MODES}
    captures = {}
    for i, p in enumerate(passes):
        mode = p["mode"]
        ev.check(p["switches"] == switches(mode), "Changed projection settings")
        http.capture(p["graph"], profile, n, "mtp")
        ev.check(
            captures.setdefault(mode, p["graph"]) == p["graph"],
            "Changed graph across rounds",
        )
        ev.check(
            p["proof"]
            == ({k: ev.fingerprint(proof[k]) for k in names} if i < 3 else {}),
            "Missing serial comparison",
        )
        ev.check(
            [r["name"] for r in p["calls"]] == names and p["probe"]["name"] == names[1],
            "Changed warm-up or measured inputs",
        )
        for j, r in enumerate(p["calls"]):
            name = names[j]
            entry = sample(r, proof[name], commits[name], instrumented=False)
            if j:
                samples[mode].append(entry)
        events[mode].append(
            sample(p["probe"], proof[names[1]], commits[names[1]], instrumented=True)
        )
    rows = {}
    for k in MODES:
        run = samples[k]
        rows[k] = {
            "median": {key: median(x[key] for x in run) for key in run[0]},
            "proposal_ms": events[k],
            "proposal_mean_ms": sum(events[k]) / len(events[k]),
            "paired_decode": [
                x["decode_tps"] / y["decode_tps"]
                for x, y in zip(run, samples[MODES[0]], strict=True)
            ],
            "paired_total": [
                x["aggregate_tps"] / y["aggregate_tps"]
                for x, y in zip(run, samples[MODES[0]], strict=True)
            ],
        }
    return rows


def audit(d, a, profile, cell, anchor, prev, commits):
    n = cell[0]
    ref = ev.read(a.records / "reference.json")
    retrieval_check.provenance(d, ref, SOURCE, a.git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["width"] == n
        and d["anchor"] == anchor["verified"]
        and d["config"] == http.config(profile, n)
        and d["revision"] == anchor["revision"]
        and d["limit"] == base.LIMIT
        and d["traces"] == anchor["traces"]
        and d["cache"] == anchor["cache"]
        and d["http"] == prev
        and base.integer(d["peak"])
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Changed configuration, model or control",
    )
    return summarize(d["passes"], cell, profile, anchor["proof"], commits)


def options(p):
    http.options(p)
    p.add_argument("--http", type=Path, default=http.OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    options(p)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    p.add_argument(
        "--profiles", nargs="+", choices=http.PROFILES, default=list(http.PROFILES)
    )
    a = p.parse_args()
    for profile in a.profiles:
        table = {}
        for cell in base.members("many"):
            _, anchor, prev, commits = inputs(a, profile, cell)
            w = cell[0]
            d = ev.read(a.folder / http.filename(profile, w))
            rows = table[str(w)] = audit(d, a, profile, cell, anchor, prev, commits)
            for k, v in rows.items():
                print(profile, w, k, v["median"], v["proposal_mean_ms"])
        out = a.folder / f"{profile}-summary.json"
        if a.write:
            out.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
        ev.check(ev.read(out) == table, "Stale ablation summary")


if __name__ == "__main__":
    main()
