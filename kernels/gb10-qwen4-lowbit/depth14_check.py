"""Compare two fixed placements of P4 across the same 40-layer W3 model."""

import argparse
import json
from pathlib import Path

import answer_time
import blend_check as blend
import blend_paired as joint
import blend_plan
import evidence as ev
import spectral_eval_check as shared

OUT = ev.OUT.parent / "depth14"
STARTS = {"early14": 0, "late14": 24}
PROFILES = tuple(STARTS)
SOURCES = blend.SOURCES | {
    "spectral_eval_run.py",
    "spectral_eval_check.py",
    "depth14_run.py",
    "depth14_check.py",
    "blend_paired.py",
    "w3_compare.py",
    "answer_time.py",
    "paired.py",
}
PARENTS = {
    "ring-mid": "c61077ed77034389e21f8a72deae5463674a5c6f89fc66ee0fcde822bb839c57",
    "microscale": "b78ca2c0fa84d425d064e69674df0ad312953e7c2c763d3db0757c8fbf8e6285",
}
RESIDENT = 26_122_424_056


# Keep the QSA / DeltaNet composition unchanged by translating by a multiple
# of four. The last two layers stay W3 on both sides. No calibration examples.
def recipe(key):
    start = STARTS[key]
    mask = [3 if start <= i < start + 14 else 0 for i in range(40)]
    return {"mask": mask, **blend_plan.footprint(mask)}


def plan(refs):
    ev.check(
        [refs[t]["cache"] for t in ("w3", "p4")] == list(PARENTS.values()),
        "Expected measured W3 and P4 sources",
    )
    choices = {key: recipe(key) for key in PROFILES}
    for key, layout in choices.items():
        selected = [i for i, v in enumerate(layout["mask"]) if v == 3]
        ev.check(
            layout["resident_bytes"] == RESIDENT
            and selected == list(range(STARTS[key], STARTS[key] + 14))
            and sum(i % 4 == 3 for i in selected) == 3,
            "Changed precision budget or attention mix",
        )
    w = {
        "plans": choices,
        "non_expert": refs["p4"]["non_expert"],
        "parents": PARENTS,
        "revision": ev.REVISION,
    }
    return {**w, "verified": ev.fingerprint(w)}


def control(a):
    refs = blend.references(a.inputs, a.git)
    return refs, plan(refs), None, {k: k for k in PROFILES}


def report(a):
    refs, weights, _, _ = control(a)
    root = a.inputs / ("lowbit" if (a.inputs / "lowbit").is_dir() else "raw")
    series = blend.peer.reference_times(refs["original"], root, a.inputs, a.git)
    series["ring-mid"] = refs["w3_labels"]["results"], refs["w3"]["timed"]
    series["microscale"] = refs["p4_labels"]["results"], refs["p4_labels"]["timed"]
    wiki = {
        name: refs[key]["wiki"]
        for name, key in zip(
            joint.BASES, ("ref", "w3_control", "p4_control"), strict=True
        )
    }
    builds = []
    records = {}
    pairs = [("reference", "attn-proj"), ("late14", "early14")]
    for name in PROFILES:
        t, c, d, stats, speed = shared.source(a, refs, weights, name, sources=SOURCES)
        builds.append(t["build"])
        records[name] = {
            "wiki": stats,
            "speed": speed,
            "cache": t["cache"],
            "resident_bytes": t["model_bytes"] + t["tables"],
            "file_bytes": t["file_bytes"],
            "remix_s": t["convert_s"],
            "compared_with_original": blend.micro.outcomes(refs["original"], d),
        }
        wiki[name] = c["wiki"]
        series[name] = d["results"], d["timed"]
        pairs.extend((other, name) for other in joint.BASES)
    ev.check(
        builds[0] == builds[1] and len({v["cache"] for v in records.values()}) == 2,
        "Expected two different targets on one kernel build",
    )
    samples = {}
    for name, (rows, times) in series.items():
        answer_time.response.match(times, rows)
        samples[name] = rows, [t["total_ns"] / 1e6 for t in times]
    expected = {"reference", *joint.BASES, *PROFILES}
    return {
        "weights": weights,
        "models": records,
        "paired": shared.assess(samples, wiki, expected, tuple(pairs)),
    }


def args(p):
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--regrade", nargs=2, type=Path)
    a = p.parse_args()
    if a.plan:
        print(json.dumps(control(a)[1], sort_keys=True, allow_nan=False))
    else:
        result = report(a)
        raw = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        out = a.folder / "evaluation.json"
        if a.write:
            out.write_text(raw)
        ev.check(out.read_text() == raw, "Stale depth study")
        print(*PROFILES, RESIDENT, result["weights"]["verified"])
