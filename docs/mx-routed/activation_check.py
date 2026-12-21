"""Replay W4 activation controls with the standard library and the fixed question keys."""

import argparse
import json
import math
import subprocess
from pathlib import Path

import check as c
import fresh_check as fresh
import new_subjects as draw
import subject_check as panel
import subject_effects as effects
from check import ev

PIN = "053f0d09215153ffd7f0003cfd7acb1ecd869d37"
MODES = ("expanded4", "expanded16", "ring")
check = ev.check


def proof(row, item):
    """No measurements in this experiment. Validate the answer and cache only."""
    n = row["tokens"]
    check(
        row["input"] == item[3] and type(n) is int and 1 <= n <= draw.LIMIT,
        "Wrong prompt or length",
    )
    for key in ("logits", "output"):
        ev.sha(row[key])
    check(type(row["eos"]) is bool and (row["eos"] or n == draw.LIMIT), "Wrong stop")
    check(
        len(row["letters"]) == 4
        and all(type(v) is float and math.isfinite(v) for v in row["letters"]),
        "Invalid scores",
    )
    peak = panel.LETTERS[max(range(4), key=row["letters"].__getitem__)]
    check(
        row["choice"] == peak
        and row["first"] in (peak, "other")
        and row["letter"] in panel.OTHER,
        "Wrong choice",
    )
    options = set(panel.LETTERS)
    for field, grade in (
        ("letter", "correct"),
        ("first", "first_correct"),
        ("choice", "choice_correct"),
    ):
        mark = row[grade]
        check(type(mark) is bool, "Expected Boolean grade")
        if mark:
            options.intersection_update({row[field]})
        else:
            options.discard(row[field])
    check(options, "Inconsistent answers")
    if n == 2 and row["first"] != "other":
        token = 32 + panel.LETTERS.index(row["first"])
        check(
            row["output"] in [ev.fingerprint([token, i]) for i in ev.EOS],
            "Changed short answer",
        )
    return ev.cache_size(row["cache"], item[2] + n - 1), options


def sources(run, mode, original, git):
    c.attest(run, original["weights"], git)
    check(
        run["activation"] == mode
        and run["selection"] == draw.DIGEST
        and run["anchor"] == original["verified"]
        and run["helpers"] == original["helpers"]
        and run["script"] == c.sha(c.HERE / "activations.py")
        and all(
            run[k] == original[k]
            for k in (
                "host",
                "weights",
                "split",
                "build",
                "sources",
                "revision",
                "torch",
                "driver",
            )
        ),
        "Changed activation method, anchor or weights",
    )
    if git:
        for file in ("activations.py", "activations.md"):
            b = subprocess.check_output(
                ["git", "show", f"{PIN}:docs/mx-routed/{file}"], cwd=c.ROOT
            )
            check(b == (c.HERE / file).read_bytes(), "Changed activation protocol")
    check(len(run["rows"]) == 1000, "Missing questions")
    for record, n in zip(run["controls"], (8, 144, 1024), strict=True):
        check(
            record["rows"] == n
            and record["elements"] == n * 512
            and type(record["changed"]) is int
            and 0 < record["changed"] <= n * 512,
            "Missing encoder test",
        )


def grading(answers):
    """Account for all changes between the restricted choice and parsed generation."""
    preferred = [row for row in answers if row["choice_correct"] and not row["correct"]]
    unreadable = sum(row["letter"] == "other" for row in preferred)
    gained = sum(not row["choice_correct"] and row["correct"] for row in answers)
    grades = effects.answers(answers)
    check(
        grades["choice"] - len(preferred) + gained == grades["correct"],
        "Unaccounted grades",
    )
    return {
        "correct_to_unreadable": unreadable,
        "correct_to_wrong_letter": len(preferred) - unreadable,
        "wrong_to_correct": gained,
    }


def compare(bf, before, after):
    """Tabulate reversals within the original BF16-matched questions."""
    for left, right in ((bf, before), (bf, after), (before, after)):
        panel.paired(left, right)
    d = effects.moves(before, after)
    counts = {"".join(f"{n:03b}"): 0 for n in range(8)}
    for a, b, candidate in zip(bf, before, after, strict=True):
        flags = "".join("1" if m["correct"] else "0" for m in (a, b, candidate))
        counts[flags] += 1
    check(
        counts["001"] + counts["101"] == d["gains"]
        and counts["010"] + counts["110"] == d["losses"],
        "Missing transition",
    )
    return {
        "changes": d,
        "bf_a4_a16": counts,
        "choice_gains": sum(
            a["choice_correct"] and not b["choice_correct"]
            for a, b in zip(after, before, strict=True)
        ),
        "choice_losses": sum(
            b["choice_correct"] and not a["choice_correct"]
            for a, b in zip(after, before, strict=True)
        ),
    }


def summarize(arms, reference, source, items, labels):
    check(arms["expanded4"] == source, "FP4 projection reference mismatch")
    check(
        len(items) == draw.COUNT == len(reference) == 1000 and set(arms) == set(MODES),
        "Missing comparison",
    )
    rows = {"reference": reference, **arms}
    available = [set(panel.LETTERS) for _ in items]
    if labels is not None:
        check(len(labels) == len(items), "Missing key")
        available = [{k} for k in labels]
    by_arm = {}
    for name, answers in rows.items():
        cells = 0
        for i, (r, item) in enumerate(zip(answers, items, strict=True)):
            total, possible = proof(r, item)
            available[i].intersection_update(possible)
            check(available[i], "Inconsistent key between runs")
            cells += total
        n = sum(a["tokens"] for a in answers)
        panel.paired(reference, answers)
        by_arm[name] = {
            "grades": effects.answers(answers),
            "from_restricted_choice": grading(answers),
            "changes": effects.moves(reference, answers),
            "tokens": n,
            "logits": n * ev.V,
            "cache": cells,
            "signature": ev.fingerprint(answers),
        }
    x, y = arms["expanded4"], arms["expanded16"]
    panel.paired(arms["ring"], y)
    detail = compare(reference, x, y)
    deltas = [int(b["correct"]) - int(a["correct"]) for a, b in zip(x, y, strict=True)]
    subjects = {}
    for j, s in enumerate(draw.SUBJECTS):
        part = slice(j * 100, (j + 1) * 100)
        group = compare(reference[part], x[part], y[part])
        group["correct"] = {
            k: sum(q["correct"] for q in v[part]) for k, v in rows.items()
        }
        subjects[s] = group
    return {
        "arms": by_arm,
        "a4_to_bf16_activation": detail,
        "ring_to_expanded16": effects.moves(arms["ring"], y),
        "subjects": subjects,
        "paired_interval_97_5": effects.band(deltas),
        "paired_exploratory_p": effects.exact(deltas.count(1), deltas.count(-1)),
        "baseline_margins": effects.margins(reference, y),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=c.OUT)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--labels", action="store_true")
    args = cli.parse_args()
    model = c.sha(c.OUT / "manifest.json")
    original = ev.read(c.OUT / "fresh.json")
    control = ev.read(c.OUT / "score.json")
    for run in (original, control):
        c.attest(run, model, args.git)
    fresh.sources(original, control, args.git)
    anchors = ev.read(c.OUT / "fresh-summary.json")
    baseline = ev.read(draw.OUT / "reference.json")
    plan = ev.read(draw.PLAN)
    items = draw.validate(plan)
    labels = None
    if args.labels:
        cases = list(draw.cases())
        labels = [row[4] for row in cases]
        check(
            ev.fingerprint(labels) == plan["key"]
            and ev.fingerprint([row[3] for row in cases]) == plan["prompts"]
            and [list(row[1:3]) for row in cases] == [t[:2] for t in items],
            "Different answer key",
        )
    panel.audit(baseline, draw.OUT.parent, "reference", items, args.git, gold=labels)
    check(
        anchors["verified"] == original["verified"]
        and anchors["reference_sha"] == baseline["verified"],
        "Different streaming record",
    )
    controls = []
    for row, item in zip(original["rows"], items, strict=True):
        fresh.record(row["answer"], row["controls"])
        check(row["answer"]["input"] == item[3], "Non-paired premise")
        controls.append(row["answer"])
    check(ev.fingerprint(controls) == anchors["proof"], "Unexpected anchor")
    docs = {k: ev.read(args.folder / (k + ".json")) for k in MODES}
    for mode, doc in docs.items():
        sources(doc, mode, original, args.git)
        check(doc["controls"] == docs["expanded4"]["controls"], "Inconsistent control")
    report = summarize(
        {k: v["rows"] for k, v in docs.items()},
        baseline["proof"],
        controls,
        items,
        labels,
    )
    report.update(
        inputs={k: v["verified"] for k, v in docs.items()},
        anchor=original["verified"],
        reference=baseline["verified"],
        protocol=PIN,
        controls=docs["expanded4"]["controls"],
    )
    out = args.folder / "activation-summary.json"
    if args.write:
        with out.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    check(
        ev.fingerprint(report) == ev.fingerprint(ev.read(out)),
        "Stale activation report",
    )
    print(
        "Correct by arm",
        [(k, v["grades"]["correct"]) for k, v in report["arms"].items()],
    )
    print("A4 to BF16", report["a4_to_bf16_activation"])


if __name__ == "__main__":
    main()
