"""Decompose changes to four-option decisions and generated KMMLU answers.

The strict margin bound is diagnostic and uses both sets of measured logits.
It is never used to skip inference or predict the next token.
"""

import argparse
import csv
import io
from fractions import Fraction
from pathlib import Path

import evidence as ev
import h16_margin_chart
import summarize

BASE = "reference"
W3 = "ring-mid"
FULL = "parity-h16"
REFIT = "polish-h16"
JOINT = "joint-h16"
DEFAULT = ((BASE, W3), (BASE, FULL), (BASE, REFIT), (W3, FULL), (FULL, REFIT))
PARTIAL = (
    (BASE, JOINT),
    (FULL, JOINT),
    (W3, JOINT),
    ("even-h16", JOINT),
    ("matched-h16", JOINT),
)
BINS = ("tie", "(0,0.5]", "(0.5,1]", "(1,2]", "(2,4]", "(4,inf)")


def scores(x):
    values = x["scores"]
    ev.check(
        len(values) == 4
        and all(ev.finite(v) for v in values)
        and x["choice"] == "ABCD"[values.index(max(values))],
        "Bad four-way decision",
    )
    return list(map(Fraction, values))


def decision(x, y):
    a, b = scores(x), scores(y)
    old = a.index(max(a))
    gap = a[old] - max(v for i, v in enumerate(a) if i != old)
    shifts = [v - u for u, v in zip(a, b, strict=True)]
    swing = max(shifts) - min(shifts)
    safe = gap > swing
    flipped = x["choice"] != y["choice"]
    # Any competing answer j can gain at most the largest pairwise shift.
    # Equal scores may cross the first-index tie break, so use strict >.
    ev.check(not (safe and flipped), "Impossible rank change")
    bucket = sum(gap > edge for edge in (0, Fraction(1, 2), 1, 2, 4))
    return bucket, safe, flipped


def paired(x, y, old, new):
    held = "output_sha256" in old
    sequence = "output_sha256" if held else "output"
    ev.check(
        all(x[k] == y[k] == old[k] == new[k] for k in ("subject", "row"))
        and x["ids_sha256"] == y["ids_sha256"]
        and (
            (
                old["ids_sha256"] == x["ids_sha256"]
                and new["ids_sha256"] == y["ids_sha256"]
            )
            if held
            else (
                old["output"][0] == x["token_id"] and new["output"][0] == y["token_id"]
            )
        ),
        "Mismatched prompts or continuations",
    )
    bucket, safe, flipped = decision(x, y)
    lost = x["choice_correct"] and not y["choice_correct"]
    gained = y["choice_correct"] and not x["choice_correct"]
    changed = old["letter"] != new["letter"]
    ev.check(
        (flipped or x["choice_correct"] == y["choice_correct"])
        and (changed or old["correct"] == new["correct"])
        and not (flipped and x["choice_correct"] and y["choice_correct"])
        and not (changed and old["correct"] and new["correct"]),
        "Inconsistent paired grade",
    )
    return bucket, {
        "questions": 1,
        "strictly_stable": safe,
        "choice_changed": flipped,
        "choice_lost": lost,
        "choice_gained": gained,
        **({} if held else {"token_changed": x["token_id"] != y["token_id"]}),
        "sequence_changed": old[sequence] != new[sequence],
        "answer_changed": changed,
        "answer_lost": old["correct"] and not new["correct"],
        "answer_gained": new["correct"] and not old["correct"],
        "answer_changed_same_choice": changed and not flipped,
        "sequence_changed_stable": safe and old[sequence] != new[sequence],
        "answer_changed_stable": safe and changed,
        "unreadable_before": old["letter"] == "other",
        "unreadable_after": new["letter"] == "other",
    }


def analyze(left, right):
    rows = [
        paired(*args) for args in zip(left[0], right[0], left[1], right[1], strict=True)
    ]
    ev.check(len(rows) == 250, "Incomplete KMMLU")
    keys = list(rows[0][1])
    groups = {}
    for i, name in enumerate((*BINS, "all")):
        groups[name] = {
            k: sum(row[k] for j, row in rows if j == i or name == "all") for k in keys
        }
    ev.check(
        all(groups["all"][k] == sum(groups[g][k] for g in BINS) for k in keys),
        "Incomplete partition",
    )
    return groups


def measurements(records, names, git):
    raw = ev.read(records / "reference.json")
    ref = ev.read(records / "lossless-plus.json")
    natural = ev.read(records / "lossless-plus-answers.json")
    for record in (raw, ref):
        ev.validate(record, raw)
        summarize.sources(record, git)
    ev.continuations(natural, ref, natural)
    summarize.sources(natural, git, answers=True)
    ev.check(raw["quality"] == ref["quality"], "Changed BF16 control")
    data = {BASE: (raw["quality"]["kmmlu"], natural["answers"])}
    for key in sorted(names - {BASE}):
        group = (
            "parity-model"
            if key in (W3, FULL)
            else "h16-refit"
            if key == REFIT
            else "h16-partial"
        )
        root = records.parent / group
        model = ev.read(root / (key + ".json"))
        answers = ev.read(root / (key + "-answers.json"))
        ev.check(model["profile"] == key, "Changed profile")
        ev.validate(model, raw)
        ev.continuations(answers, model, natural)
        summarize.sources(model, git)
        summarize.sources(answers, git, answers=True)
        data[key] = (model["quality"]["kmmlu"], answers["answers"])
    return data


def rows(records, pairs, git):
    data = measurements(records, {k for pair in pairs for k in pair}, git)
    for x, y in pairs:
        for bucket, row in analyze(data[x], data[y]).items():
            yield {"before": x, "after": y, "margin": bucket, **row}


def holdout_rows(records, git):
    import answer_effects
    import final_summary

    baseline = ev.read(records.parent / "holdout" / "reference.json")
    development = ev.read(records / "reference.json")["quality"]["kmmlu"]
    existing = {(r["subject"], r["row"]) for r in development}
    data = {}
    for name in (BASE, W3, FULL, REFIT):
        if name == BASE:
            report, control = baseline, ev.read(records / "reference.json")
        else:
            root = records.parent / ("h16-refit" if name == REFIT else "parity-model")
            report = ev.read(root / "answers450" / (name + ".json"))
            control = ev.read(root / (name + ".json"))
        final_summary.audit(report, baseline, control, git)
        answers = [r for r in report["results"] if r["task"] == "kmmlu"]
        ev.check(
            not existing.intersection((r["subject"], r["row"]) for r in answers),
            "Development question in second panel",
        )
        # These records keep sequence hashes and a first-token correctness flag.
        # They cannot tell whether two incorrect first token IDs were identical.
        first = [
            {
                "subject": r["subject"],
                "row": r["row"],
                "ids_sha256": r["ids_sha256"],
                "scores": r["option_logits"],
                "choice": answer_effects.rank(r)[0],
                "choice_correct": r["choice"],
            }
            for r in answers
        ]
        data[name] = (first, answers)
    for x, y in DEFAULT:
        for bucket, row in analyze(data[x], data[y]).items():
            yield {"before": x, "after": y, "margin": bucket, **row}


def report(records, git, *, partial=False, holdout=False, write=False):
    ev.check(not (partial and holdout), "No joint model in this four-model panel")
    table = list(
        holdout_rows(records, git)
        if holdout
        else rows(records, PARTIAL if partial else DEFAULT, git)
    )
    stem = "margins-holdout" if holdout else "margins"
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    parent = records.parent / ("h16-partial" if partial else "h16-refit")
    output = parent / (stem + ".csv")
    if write:
        output.write_text(text.getvalue())
    ev.check(output.read_bytes() == text.getvalue().encode(), "Stale margins")
    pair = ("even-h16", JOINT) if partial else (FULL, REFIT)
    heading = (
        "보정 위치를 바꾸면 어떤 답이 달라질까"
        if partial
        else "같은 비트 수로 다시 압축하면 어떤 답이 달라질까"
    )
    subtitle = (
        "균등 배치 → 가중치로 선택" if partial else "기존 H16 → 배율과 부호 재보정"
    )
    if holdout:
        heading = "별도 250문항에서 나타난 선택지와 생성 답안의 변화"
    chart = h16_margin_chart.render(
        [item for item in table if (item["before"], item["after"]) == pair],
        heading,
        subtitle,
    )
    figure = parent / (stem + ".svg")
    if write:
        figure.write_text(chart)
    ev.check(figure.read_bytes() == chart.encode(), "Stale margin figure")
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--holdout", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    results = report(
        a.records, a.git, partial=a.partial, holdout=a.holdout, write=a.write
    )
    print("Verified", len(results), "paired KMMLU rows")
