"""Verify the streamed, paired W4 follow-up against the frozen protocol.

Only the optional --labels flag needs the cached KMMLU files. Everything else
uses the Python standard library and the public hashes, timings and decisions.
"""

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path
from statistics import median

import check as c
import new_subjects as draw
import subject_check as panel
import subject_effects
from check import ev

PLAN_COMMIT = "14e59d80cb7b6e396345dfba1e7f7f766a1177ef"
SCRIPTS = ("choice.py", "policy.py", "streaming.py", "fresh.py")
HELPERS = ("subject_run", "new_subjects", "subject_check")
REPEATS = 8192
SEED = 74119
ORDER = ("usual", "later")


def sources(doc, scalar, git):
    c.mtp_identity(doc, scalar, "fresh")
    ev.check(
        doc["selection"] == draw.DIGEST
        and doc["script"] == c.sources(SCRIPTS)
        and doc["letters"] == [32, 33, 34, 35]
        and doc["helpers"] == {n: c.sha(c.LOW / (n + ".py")) for n in HELPERS},
        "Wrong policy, input or timer",
    )
    if git:
        files = [c.HERE / n for n in (*SCRIPTS, "plan.md")] + [draw.PLAN]
        helpers = [c.LOW / (n + ".py") for n in HELPERS]
        for rev, paths in (
            (PLAN_COMMIT, files + helpers),
            (c.REV, helpers + [draw.PLAN]),
        ):
            for f in paths:
                data = subprocess.check_output(
                    ["git", "show", f"{rev}:{f.relative_to(c.ROOT)}"], cwd=c.ROOT
                )
                ev.check(
                    hashlib.sha256(data).hexdigest() == c.sha(f),
                    "Different precommitted file",
                )


def record(answer, controls):
    """Classify only after checking that both arms equal the native W4 proof."""
    ev.check(set(controls) == set(ORDER), "Missing conditions")
    first = controls["usual"]["first"]
    n = answer["tokens"]
    ev.check(
        type(first) is int
        and 0 <= first < ev.V
        and type(n) is int
        and 1 <= n <= draw.LIMIT,
        "Token ID or length",
    )
    hit = 32 <= first <= 35
    expected = "ABCD"[first - 32] if hit else "other"
    ev.check(
        answer["first"] == expected and (first in ev.EOS) == (n == 1), "Letter flag"
    )
    if n <= 2:
        candidates = [[first]] if n == 1 else [[first, t] for t in ev.EOS]
        ev.check(
            answer["eos"] is True
            and answer["output"] in [ev.fingerprint(ids) for ids in candidates],
            "Wrong early stop",
        )
    for name, t in controls.items():
        defer = hit and name == "later"
        ev.check(
            type(t["first"]) is int
            and t["first"] == first
            and t["deferred"] is defer
            and t["primed"] is (n > 1 + int(defer))
            and t["proof"] == ev.fingerprint(answer),
            "Control or branch changed",
        )
        c.proposal(t, {"task": "kmmlu", "length": n}, start=1 + int(defer))
    if not hit:
        ev.check(
            controls["usual"] == controls["later"], "Different draft on the same path"
        )
    return ("two" if n == 2 else "continued") if hit else "other"


def group_row(row, i, item, gold=None):
    ev.check(type(row["index"]) is int and row["index"] == i, "Order")
    answer = row["answer"]
    control = row["controls"]
    group = record(answer, control)
    first = ORDER if i % 2 == 0 else ORDER[::-1]
    stamps = {k: ev.fingerprint(v) for k, v in control.items()}
    legs = {"usual": {}, "later": {}}
    order = first + first[::-1]
    for j, (run, mode) in enumerate(zip(row["timed"], order, strict=True)):
        ev.check(
            run["policy"] == mode and run["control"] == stamps[mode],
            "Wrong policy or order",
        )
        t = run["result"]
        elements, _ = panel.validate_row(answer, t, item, gold)
        legs[order[2 * (j // 2)]][mode] = t
    return {
        "subject": item[0],
        "group": group,
        "input_tokens": item[2],
        "answer": answer,
        "elements": elements,
        "legs": legs,
    }


def interval(rows):
    """Sample paired two-run totals with replacement, separately by subject."""
    rng = random.Random(SEED)
    left = [0] * REPEATS
    right = [0] * REPEATS
    for name in draw.SUBJECTS:
        cases = [r["clocks"] for r in rows if r["subject"] == name]
        ev.check(len(cases) == draw.ROWS, "Missing stratum")
        for i in range(REPEATS):
            a, b = zip(*rng.choices(cases, k=draw.ROWS), strict=True)
            left[i] += sum(a)
            right[i] += sum(b)
    v = sorted(100 * (1 - b / a) for a, b in zip(left, right, strict=True))
    lo = REPEATS // 40
    return [v[lo], v[-1 - lo]]


def stats(rows, orders=ORDER):
    if not rows:
        return {"n": 0}

    # Each question contributes once. Divide sums by two when pooling orders.
    def measure(k):
        by_mode = {
            m: [sum(r["legs"][o][m][k] for o in orders) for r in rows] for m in ORDER
        }
        x, y = (by_mode[m] for m in ORDER)
        before, after = sum(x), sum(y)
        scale = len(orders)
        return {
            "usual_sum_ns": before,
            "later_sum_ns": after,
            "runs_per_policy": len(rows) * scale,
            "usual_s": before / (scale * 1e9),
            "later_s": after / (scale * 1e9),
            "reduction_pct": 100 * (1 - after / before),
            "faster": sum(a > b for a, b in zip(x, y, strict=True)),
            "median_saved_ms": median(a - b for a, b in zip(x, y, strict=True))
            / (scale * 1e6),
        }

    first = measure("first")
    total = measure("total")
    tail = [total[k] - first[k] for k in ("usual_s", "later_s")]
    labels = subject_effects.answers([r["answer"] for r in rows])
    labels["first_correct"] = labels.pop("first")
    labels["choice_correct"] = labels.pop("choice")
    return dict(
        labels,
        first=first,
        total=total,
        tail_s=tail,
    )


def summarize(doc, items, labels=None):
    ev.check(
        len(doc["rows"]) == len(items) == 1000
        and draw.LIMIT == c.holdout.LIMITS["kmmlu"] == 32,
        "Panel length",
    )
    for warm, (i, name) in zip(
        doc["warm"], ((i, k) for i in (0, 1, 100, 101) for k in ORDER), strict=True
    ):
        ev.check(warm["index"] == i and warm["policy"] == name, "Warmup sequence")
        panel.validate_row(doc["rows"][i]["answer"], warm["result"], items[i])
    rows = [
        group_row(row, i, items[i], labels[i] if labels else None)
        for i, row in enumerate(doc["rows"])
    ]
    answers = [r["answer"] for r in rows]
    tokens = sum(a["tokens"] for a in answers)
    cells = sum(r["elements"] for r in rows)
    proof = ev.fingerprint(answers)
    for r in rows:
        r["clocks"] = [sum(r["legs"][o][m]["total"] for o in ORDER) for m in ORDER]
    by_subject = {
        s: stats([r for r in rows if r["subject"] == s]) for s in draw.SUBJECTS
    }
    by_group = {
        g: stats([r for r in rows if r["group"] == g])
        for g in ("two", "continued", "other")
    }
    direction = {o: stats(rows, (o,)) for o in ORDER}
    return {
        "verified": doc["verified"],
        "protocol": PLAN_COMMIT,
        "draw": draw.DIGEST,
        "proof": proof,
        "prompts": sum(r["input_tokens"] for r in rows),
        "tokens": tokens,
        "logits": tokens * ev.V,
        "cache": cells,
        "all": stats(rows),
        "by_subject": by_subject,
        "by_start": by_group,
        "by_order": direction,
        "interval_pct": interval(rows),
    }


def explorations(rows, reference):
    """Separate the observed BF16-to-W4 changes from the W4 timing comparison."""
    targets = [r["answer"] for r in rows]
    panel.paired(reference, targets)
    return {
        "bf16": subject_effects.answers(reference),
        "w4": subject_effects.answers(targets),
        "cross": subject_effects.moves(reference, targets),
        "margins": subject_effects.margins(reference, targets),
        "proposals": {
            m: {
                k: sum(sum(r["controls"][m][k]) for r in rows)
                for k in ("drafted", "checked", "accepted")
            }
            for m in ORDER
        },
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--labels", action="store_true")
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--folder", type=Path, default=c.OUT)
    args = cli.parse_args()
    f = args.folder
    model = c.sha(f / "manifest.json")
    doc = ev.read(f / "fresh.json")
    scalar = ev.read(f / "score.json")
    for run in (doc, scalar):
        c.attest(run, model, args.git)
    sources(doc, scalar, args.git)
    plan = ev.read(draw.PLAN)
    items = draw.validate(plan)
    gold = None
    if args.labels:
        cases = list(draw.cases())
        gold = [row[4] for row in cases]
        ev.check(
            ev.fingerprint(gold) == plan["key"]
            and ev.fingerprint([row[3] for row in cases]) == plan["prompts"]
            and [list(row[1:3]) for row in cases] == [t[:2] for t in items],
            "Wrong cached questions or labels",
        )
    summary = summarize(doc, items, gold)
    ref = ev.read(draw.OUT / "reference.json")
    panel.audit(ref, draw.OUT.parent, "reference", items, args.git, gold=gold)
    summary["exploratory"] = explorations(doc["rows"], ref["proof"])
    summary["reference_sha"] = ref["verified"]
    output = f / "fresh-summary.json"
    if args.write:
        with output.open("x") as h:
            json.dump(summary, h, ensure_ascii=False, allow_nan=False, indent=2)
            h.write("\n")
    ev.check(summary == ev.read(output), "Changed W4 streaming summary")
    print(
        "W4",
        summary["all"]["n"],
        summary["all"]["total"]["reduction_pct"],
        summary["interval_pct"],
    )


if __name__ == "__main__":
    main()
