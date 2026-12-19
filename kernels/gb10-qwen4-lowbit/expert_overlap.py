"""Compare actual answers after W3 scale refits; no timing or cross-weight bit claims."""

import argparse
import json
from collections import Counter
from pathlib import Path

import expert_answers_check as trial
from expert_answers_check import ev, panel

MODES = trial.PROFILES
FOLDER = trial.FOLDER


def agreement(rows):
    """Tabulate all three predictions on each question, preserving pair identities."""
    ev.check(tuple(rows) == MODES, "Unexpected W3 order")
    cells = {}
    for group in ("all", *trial.holdout.LIMITS):
        correct = Counter()
        same = 0
        for answers in zip(*rows.values(), strict=True):
            base = answers[0]
            ev.check(
                len({(a["task"], a["ids_sha256"]) for a in answers}) == 1,
                "Unpaired prompt",
            )
            if group != "all" and base["task"] != group:
                continue
            key = "".join("1" if a["correct"] else "0" for a in answers)
            match = len({a["output_sha256"] for a in answers}) == 1
            ev.check(
                not match or key in ("000", "111"),
                "Inconsistent label for identical answer",
            )
            same += match
            correct[key] += 1
        cells[group] = {"patterns": dict(sorted(correct.items())), "same_output": same}
    return cells


def summarize(folder, inputs, git):
    _, labels = trial.controls(inputs, git)
    summaries = {}
    rows = {}
    common = None
    for mode in MODES:
        d = ev.read(folder / (mode + "-draft.json"))
        stats = trial.audit(d, inputs, mode, "draft", git)
        if common is None:
            common = d
        ev.check(
            d["build"] == common["build"] and d["sources"] == common["sources"],
            "Mixed builds",
        )
        rows[mode] = [r["result"] for r in d["answers"]]
        summaries[mode] = {"record": d["verified"], **stats}
        if mode != MODES[0]:
            summaries[mode]["comparisons"] = panel.contrasts(
                labels, rows[mode], controls=("reference", "ring-mid")
            )
    return {
        "models": summaries,
        "order": list(MODES),
        "draws": panel.paired.REPEATS,
        "seed": panel.paired.SEED,
        "overlap": agreement(rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    p.add_argument("--inputs", type=Path, default=FOLDER.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = summarize(a.folder, a.inputs, a.git)
    f = a.folder / "answers.json"
    if a.write:
        with f.open("x") as out:
            json.dump(data, out, indent=2, allow_nan=False)
            out.write("\n")
    ev.check(ev.read(f) == data, "Wrong changes in W3 answers")
    print(data["overlap"]["all"])
