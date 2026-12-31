"""Combine GB10 settings selected on earlier runs and retest in fresh processes.

The primary steady-state endpoint is the repeated 200-item JSON. Conversation
and prose are regression guards. Do not combine percentages from different
experiments. No part of the selection changes target weights or logits.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

DRIVER = Path(__file__).resolve()
sys.path.insert(0, str(DRIVER.parent))
import check_hf_wide as wide
import evidence as ev

OUT = wide.OUT.parent / "hf-combined"
PINS = {
    "jobs": "c9027c2ced8956025ee66404d966022dc1adfd93",
    "resident": "60574a1707c20425b1bdbbf8b2a9abc5c703f919",
}
MIN_GAIN = 1.005
MIN_OTHER = 0.98
ARMS = ("wide", "combined", "combined", "wide")


def source_tables(inputs, verify, git):
    out = {}
    for family, rev in PINS.items():
        folder = inputs / ("hf-" + family)
        data = ev.read(folder / "summary.json")
        ev.check(data["revision"] == rev, "Changed selection build")
        if verify:
            ev.check(
                wide.report(folder, inputs, git, family) == data,
                "Unverified selection inputs",
            )
        out[family] = data
    return out


def durations(data, mode, label):
    table = data["profiles"][mode]
    names = [r["arm"] for r in table["rows"]]
    ev.check(names.count(label) == 2, "Expected two opposite-order observations")
    out = []
    for i, entry in enumerate(table["rows"]):
        ev.check(entry["index"] == i, "Changed observation order")
        if entry["arm"] != label:
            continue
        values = {"first": entry["to_output_s"]}
        for k in (*wide.CASES, "all"):
            # Throughput needs a reciprocal before pooling equal-length runs.
            rate = entry[k + "_tps"]
            ev.check(ev.finite(rate) and rate > 0, "Bad rate")
            values[k] = 1 / rate
        ev.check(ev.finite(values["first"]) and values["first"] > 0, "Bad time")
        out.append(values)
    return out


def compare(data, mode, arm):
    rows = durations(data, mode, "wide")
    other = durations(data, mode, arm)
    metrics = {}
    for key in rows[0]:
        a = [r[key] for r in rows]
        b = [r[key] for r in other]
        metrics[key] = {
            "paired": [x / y for x, y in zip(a, b, strict=True)],
            "ratio": sum(a) / sum(b),
        }
    return metrics


def pick(candidates, metric):
    winner, score = "wide", 1.0
    for arm, record in candidates.items():
        ratios = record["metrics"]
        endpoint = ratios[metric]
        # Treat a mixed direction as inconclusive. A single slow
        # conversation must not be hidden by a higher JSON rate.
        stable = min(endpoint["paired"]) > 1 and endpoint["ratio"] >= MIN_GAIN
        protected = all(
            min(ratios[k]["paired"]) >= MIN_OTHER for k in ("conv", "prose")
        )
        record.update(consistent=stable, guard=protected)
        if stable and protected and endpoint["ratio"] > score:
            winner, score = arm, endpoint["ratio"]
    return winner


def candidates(mode):
    jobs = [("jobs", j) for j in ("jobs", "expert", "broad")]
    layout = [("resident", item) for item in wide.RESIDENT]
    if mode == "bf16":
        jobs.append(("jobs", "vectors"))
        layout.insert(0, ("jobs", "compact"))
    return {"start": [("jobs", "start")], "jobs": jobs, "layout": layout}


def selection(tables):
    selected = {}
    for family, data in tables.items():
        ev.check(data["revision"] == PINS[family], "Wrong selection run")
        for mode in wide.snapshot.PINS:
            rows = data["profiles"][mode]["rows"]
            ev.check(
                [r["arm"] for r in rows] == list(wide.order(family, mode)),
                "Missing or reordered selection rows",
            )
    for mode in wide.snapshot.PINS:
        choices = {}
        audit = {}
        for key, options in candidates(mode).items():
            group = {
                arm: {"family": trial, "metrics": compare(tables[trial], mode, arm)}
                for trial, arm in options
            }
            metric = "first" if key == "start" else "struct"
            choices[key] = pick(group, metric)
            audit[key] = group
        spec = wide.Choice(**choices).check(mode)
        selected[mode] = {"choice": spec._asdict(), "candidates": audit}
    return {
        "input": {k: ev.fingerprint(v) for k, v in tables.items()},
        "threshold": MIN_GAIN,
        "guard": MIN_OTHER,
        "profiles": selected,
    }


def combination(plan):
    return wide.Combination(
        *(
            wide.Choice(**plan["profiles"][mode]["choice"]).check(mode)
            for mode in ("bf16", "w3-shared")
        )
    )


def evidence(data, plan, mode, index, git):
    env = data["selection"]
    commit = data["hub"]["revision"]
    digest = env["script"]
    ev.sha(digest)
    ev.check(
        env["plan"] == ev.fingerprint(plan)
        and data["mode"] == mode
        and data["arm"] == ARMS[index]
        and data["index"] == index
        and (not git or digest == wide.snapshot.summarize.historical(commit, DRIVER)),
        "Changed selection, script or process order",
    )


def summarize(folder, inputs, git):
    plan = selection(source_tables(inputs, True, git))
    spec = combination(plan)
    table = wide.report(folder, inputs, git, spec)
    for mode in wide.snapshot.PINS:
        for i in range(len(ARMS)):
            row = ev.read(folder / wide.filename(mode, i))
            evidence(row, plan, mode, i, git)
        table["profiles"][mode]["comparison"] = compare(table, mode, "combined")
        table["profiles"][mode]["command"] = wide.command(mode, "combined", spec)
    return {"selection": plan, "validation": table}


def measure(a):
    plan = selection(source_tables(a.inputs, False, False))
    a.short = combination(plan)

    def augment(runner, tok, d):
        d["selection"] = {
            "plan": ev.fingerprint(plan),
            "script": hashlib.sha256(DRIVER.read_bytes()).hexdigest(),
        }

    def check(row):
        evidence(row, plan, a.measure, a.index, True)
        print(wide.audit(row, a.inputs, a.measure, a.index, True, a.short), flush=True)

    return wide.measure(a, extend=augment, validate=check)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--measure", choices=tuple(wide.snapshot.PINS))
    action.add_argument("--plan", action="store_true")
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--index", type=int, choices=range(len(ARMS)))
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    for k in ("root", "fixtures", "cached"):
        p.add_argument("--" + k, type=Path)
    a = p.parse_args()
    if a.measure:
        ev.check(a.index is not None and not a.write, "Specify one worker")
        return measure(a)
    if a.plan:
        spec = combination(selection(source_tables(a.inputs, True, a.git)))
        for mode in wide.snapshot.PINS:
            print(mode, *wide.command(mode, "combined", spec))
        return
    result = summarize(a.folder, a.inputs, a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Changed combined report")
    for mode, rows in result["validation"]["profiles"].items():
        print(mode, *rows["command"], rows["comparison"])


if __name__ == "__main__":
    main()
