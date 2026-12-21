"""Explore paired changes by subject on the fixed quantization panel.

Use the existing paired bootstrap for the primary comparison. These subgroup
tests are retrospective. Adjust all four contrasts times seven strata together.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import answer_effects
import evidence as ev
import holdout

OUT = ev.OUT.parent / "mix23-model"
COUNTS = {**holdout.COUNTS, "ko": 100, "en": 100}
EDGES = {
    "ple_mix": ("mix2", "mix3"),
    "ple_cross": ("cross2", "cross3"),
    "experts_w2": ("mix2", "cross2"),
    "experts_w3": ("mix3", "cross3"),
}


def exact(g, l):
    """Two-sided paired exact test on discordant outcomes."""
    ev.check(all(type(x) is int and x >= 0 for x in (g, l)), "Wrong discordant count")
    n = g + l
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(g, l) + 1)) / 2**n)


def holm(rows):
    ranked = sorted(rows, key=lambda x: x["p"])
    floor = 0.0
    for i, row in enumerate(ranked):
        floor = max(floor, min(1.0, (len(ranked) - i) * row["p"]))
        row["holm"] = floor


def key(row):
    return row["subject"] if row["task"] == "kmmlu" else row["task"]


def compare(left, right):
    ev.check(len(left) == len(right) == 450, "Wrong paired panel")
    groups = {k: [] for k in COUNTS}
    seen = set()
    for a, b in zip(left, right, strict=True):
        k = key(a)
        identity = (a["task"], a["subject"], a["row"])
        ev.check(
            all(a[x] == b[x] for x in ("ids_sha256", "task", "subject", "row"))
            and identity not in seen
            and k in groups
            and all(type(x["correct"]) is bool for x in (a, b)),
            "Changed row or grade",
        )
        ev.check(
            a["output_sha256"] != b["output_sha256"] or a["correct"] == b["correct"],
            "Inconsistent score",
        )
        seen.add(identity)
        groups[k].append((a, b))

    data = {}
    for name, items in groups.items():
        ev.check(len(items) == COUNTS[name], "Wrong stratum size")
        gained = [a["row"] for a, b in items if not a["correct"] and b["correct"]]
        lost = [a["row"] for a, b in items if a["correct"] and not b["correct"]]
        fields = data[name] = {
            "n": len(items),
            "correct": [
                sum(r["correct"] for r in rows) for rows in zip(*items, strict=True)
            ],
            "same": sum(a["output_sha256"] == b["output_sha256"] for a, b in items),
            "gained": gained,
            "lost": lost,
            "p": exact(len(gained), len(lost)),
        }
        if name in holdout.COUNTS:
            for k in ("first", "choice"):
                fields[k] = [
                    sum(r[k] for r in rows) for rows in zip(*items, strict=True)
                ]
            fields["letters"] = [
                {k: sum(r["letter"] == k for r in rows) for k in (*"ABCD", "other")}
                for rows in zip(*items, strict=True)
            ]
            fields["score_gap"] = [
                median(answer_effects.rank(r)[1] for r in rows)
                for rows in zip(*items, strict=True)
            ]
            stats = answer_effects.margin(items)
            fields["margin"] = stats
            ev.check(
                sum(r["lost"] for r in stats.values()) == len(lost),
                "Missing rank evidence",
            )
    return data


def report(inputs):
    summary = ev.read(inputs / "mix23-model/summary.json")
    prior = summary["comparison"]
    cells = {}
    for k, digest in summary["runs"].items():
        path = (
            "cross128-model/model2.json"
            if k == "cross3"
            else "mix23-model/" + k + ".json"
        )
        d = ev.read(inputs / path)
        ev.check(
            d["revision"] == ev.REVISION
            and d["verified"] == digest
            and ev.fingerprint({name: v for name, v in d.items() if name != "verified"})
            == digest,
            "Changed gate or embedding study",
        )
        records = [x["answers"] for x in d["passes"] if "answers" in x]
        ev.check(
            len(records) >= 2 and all(v == records[0] for v in records[1:]),
            "Different wide and compact streams",
        )
        rows = cells[k] = [x["result"] for x in records[0]]
        ev.check(ev.fingerprint(rows) == prior["digests"][k], "Wrong answers")
    edges = {name: compare(cells[x], cells[y]) for name, (x, y) in EDGES.items()}
    flat = [cell for edge in edges.values() for cell in edge.values()]
    ev.check(len(flat) == 28, "Unexpected family")
    holm(flat)
    for key, edge in edges.items():
        main = prior["effects"][key]
        ev.check(
            sum(len(r["gained"]) for r in edge.values()) == main["gained"]
            and sum(len(r["lost"]) for r in edge.values()) == main["lost"]
            and sum(r["same"] for r in edge.values()) == main["same_output"],
            "Different paired totals",
        )
    return {"models": summary["runs"], "exploratory_tests": len(flat), "strata": edges}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = report(args.inputs)
    target = args.inputs / "mix23-model/subjects.json"
    if args.write:
        with target.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    ev.check(result == ev.read(target), "Stale subject table")
    print("Checked", result["exploratory_tests"], "paired subject contrasts")
