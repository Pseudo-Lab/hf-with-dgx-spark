"""Descriptive diagnostics, separate from the prespecified paired tests.

Read public hashes and grades only. A different sequence that preserves
pass/fail is not necessarily an equally useful answer. Logit rank diagnostics
refer only to the A..D subvector at the original prompt, before generation.
"""

import argparse
import csv
import io
import json
from pathlib import Path

import evidence as ev
import holdout
import paired

REASONS = (
    "other_letter",
    "unreadable",
    "limit",
    "number",
    "format_only",
    "format_and_value",
)
GROUPS = ("under_1", "1_to_4", "at_least_4")


def loss(row):
    """Classify an observed grading failure without guessing its cause."""
    ev.check(not row["correct"], "Expected a failed answer")
    if row["task"] == "kmmlu":
        return "unreadable" if row["letter"] == "other" else "other_letter"
    if not row["eos"]:
        return "limit"
    if row["tagged"]:
        return "number"
    return "format_only" if row["last_number"] else "format_and_value"


def rank(row):
    logits = row["option_logits"]
    ev.check(
        len(logits) == 4 and all(ev.finite(x) for x in logits), "Invalid choice scores"
    )
    order = sorted(range(4), key=logits.__getitem__, reverse=True)
    top = "ABCD"[order[0]]
    if row["correct"]:
        ev.check(
            (top == row["letter"]) == row["choice"],
            "Inconsistent parsed and restricted answer",
        )
    return top, logits[order[0]] - logits[order[1]]


def margin(rows):
    def empty():
        return {
            "n": 0,
            "rank_changes": 0,
            "certified": 0,
            "certified_but_changed_output": 0,
            "lost": 0,
            "lost_with_same_rank": 0,
            "lost_with_restricted_correct": 0,
        }

    out = {key: empty() for key in GROUPS}
    for x, y in rows:
        a, gap = rank(x)
        b, _ = rank(y)
        delta = [
            v - u for u, v in zip(x["option_logits"], y["option_logits"], strict=True)
        ]
        # A common offset cancels. A strict inequality also handles ties conservatively.
        safe = gap > max(delta) - min(delta)
        if safe:
            ev.check(a == b, "Invalid choice bound")
        group = GROUPS[0 if gap < 1 else 1 if gap < 4 else 2]
        cell = out[group]
        cell["n"] += 1
        cell["rank_changes"] += a != b
        cell["certified"] += safe
        cell["certified_but_changed_output"] += (
            safe and x["output_sha256"] != y["output_sha256"]
        )
        if x["correct"] and not y["correct"]:
            cell["lost"] += 1
            cell["lost_with_same_rank"] += a == b
            cell["lost_with_restricted_correct"] += y["choice"]
    return out


def compare(left, right):
    items = list(zip(left, right, strict=True))
    ev.check(bool(items), "Empty task")
    task = left[0]["task"]
    counts = {
        "same_output": 0,
        "changed_both_right": 0,
        "changed_both_wrong": 0,
        "gained": 0,
        "lost": 0,
    }
    failures = dict.fromkeys(REASONS, 0)
    tokens = bad_tokens = lost_tokens = 0
    for x, y in items:
        ev.check(
            x["task"] == y["task"] == task and x["ids_sha256"] == y["ids_sha256"],
            "Unpaired question",
        )
        tokens += y["length"]
        if not y["correct"]:
            bad_tokens += y["length"]
        if x["output_sha256"] == y["output_sha256"]:
            flags = (
                ("letter", "first") if task == "kmmlu" else ("tagged", "last_number")
            )
            ev.check(
                all(x[k] == y[k] for k in (*flags, "length", "eos", "correct")),
                "Same output, different grade",
            )
            counts["same_output"] += 1
        elif x["correct"] == y["correct"]:
            counts["changed_both_right" if x["correct"] else "changed_both_wrong"] += 1
        elif y["correct"]:
            counts["gained"] += 1
        else:
            counts["lost"] += 1
            failures[loss(y)] += 1
            lost_tokens += y["length"]
    ev.check(
        sum(counts.values()) == len(items) and sum(failures.values()) == counts["lost"],
        "Incomplete partition",
    )
    return {
        "task": task,
        "n": len(items),
        **counts,
        **{"lost_" + key: value for key, value in failures.items()},
        "tokens": tokens,
        "incorrect_tokens": bad_tokens,
        "lost_tokens": lost_tokens,
    }


def report(history):
    groups = {}
    for name, doc in history.items():
        groups[name] = {
            task: [r for r in doc["results"] if r["task"] == task]
            for task in holdout.LIMITS
        }
    flow = []
    options = {}
    for base, name in paired.PAIRS:
        for task in holdout.LIMITS:
            x, y = groups[base][task], groups[name][task]
            flow.append({"baseline": base, "candidate": name, **compare(x, y)})
            if task == "kmmlu" and base == "reference" and name in paired.INTERNAL:
                options[name] = margin(zip(x, y, strict=True))
    return {
        "sources": {name: history[name]["verified"] for name in paired.ALL},
        "choice_margins": options,
        "transitions": flow,
    }


def export(folder, *, git, write):
    data = report(paired.load(folder, git=git))
    buf = io.StringIO()
    rows = data["transitions"]
    table = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    for name, value in (
        ("answer-effects.json", json.dumps(data, indent=2, allow_nan=False) + "\n"),
        ("answer-effects.csv", buf.getvalue()),
    ):
        path = folder / name
        if write:
            path.write_text(value)
        ev.check(path.read_text() == value, "Stale " + name)
    print(len(rows), "task contrasts,", len(data["choice_margins"]), "choice analyses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ev.OUT.parent)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--git", action="store_true")
    args = parser.parse_args()
    export(args.folder, git=args.git, write=args.write)
