"""Matched KMMLU answers, throughput and two predeclared paired tests."""

import bisect
import math
import random
from statistics import median

import evidence as ev
import new_subjects as panel

REPEATS = 8192
SEED = 74119


def exact(gained, lost):
    """Two-sided conditional test on discordant pairs, including either tail."""
    ev.check(
        all(type(n) is int and n >= 0 for n in (gained, lost)), "Bad paired counts"
    )
    n = gained + lost
    mass = sum(math.comb(n, i) for i in range(min(gained, lost) + 1))
    return min(1.0, (2 * mass) / (1 << n))


def holm(pairs):
    ev.check(
        len(pairs) == 2 and all(0 <= p <= 1 for p in pairs.values()),
        "Expected two tests",
    )
    a, b = sorted(pairs, key=pairs.get)
    p = min(1.0, 2 * pairs[a])
    return {a: p, b: max(p, pairs[b])}


def band(deltas):
    """One delta in {-1,0,1} per question, same draws for each method."""
    ev.check(
        len(deltas) == panel.COUNT
        and all(type(v) is int and -1 <= v <= 1 for v in deltas),
        "Wrong question pairs",
    )
    rng = random.Random(SEED)
    draw = rng.choices
    totals = [0] * REPEATS
    for j in range(0, panel.COUNT, panel.ROWS):
        subject = deltas[j : j + panel.ROWS]
        for i in range(REPEATS):
            totals[i] += sum(draw(subject, k=panel.ROWS))
    totals.sort()
    lo = REPEATS // 80
    return [100 * totals[i] / panel.COUNT for i in (lo, -1 - lo)]


def answers(rows):
    return {
        "n": len(rows),
        "correct": sum(x["correct"] for x in rows),
        "first": sum(x["first_correct"] for x in rows),
        "choice": sum(x["choice_correct"] for x in rows),
        "unreadable": sum(x["letter"] == "other" for x in rows),
        "limit": sum(not x["eos"] for x in rows),
        "same_first_letter": sum(x["first"] == x["letter"] != "other" for x in rows),
    }


def moves(reference, rows):
    ev.check(len(rows) == len(reference) > 0, "Mismatched pairs")
    delta = [
        int(b["correct"]) - int(a["correct"])
        for a, b in zip(reference, rows, strict=True)
    ]
    return {
        "gains": delta.count(1),
        "losses": delta.count(-1),
        "pp": 100 * sum(delta) / len(delta),
        "same_ids": sum(
            a["output"] == b["output"] for a, b in zip(reference, rows, strict=True)
        ),
        "same_logits": sum(
            a["logits"] == b["logits"] for a, b in zip(reference, rows, strict=True)
        ),
        "changed_correct": sum(
            a["correct"] and b["correct"] and a["output"] != b["output"]
            for a, b in zip(reference, rows, strict=True)
        ),
        "lost_unreadable": sum(
            v == -1 and b["letter"] == "other" for v, b in zip(delta, rows, strict=True)
        ),
        "lost_wrong_letter": sum(
            v == -1 and b["letter"] != "other" for v, b in zip(delta, rows, strict=True)
        ),
        "changed_choice": sum(
            a["choice"] != b["choice"] for a, b in zip(reference, rows, strict=True)
        ),
    }


def margins(first, rows):
    groups = [[], [], []]
    for i, a in enumerate(first):
        values = sorted(a["letters"], reverse=True)
        groups[bisect.bisect_right([1, 4], values[0] - values[1])].append(i)
    return [
        dict(n=len(g), **moves([first[i] for i in g], [rows[i] for i in g]))
        if g
        else {"n": 0}
        for g in groups
    ]


def clocks(rows, times):
    ev.check(len(rows) == len(times) > 0, "Incomplete clocks")
    total = sum(t["total"] for t in times) / 1e9
    tokens = sum(r["tokens"] for r in rows)
    correct = sum(r["correct"] for r in rows)
    return {
        "tokens": tokens,
        "seconds": total,
        "tokens_per_second": tokens / total,
        "correct_per_minute": 60 * correct / total,
        "median_first_ms": median(t["first"] for t in times) / 1e6,
        "median_ms": median(t["total"] for t in times) / 1e6,
        "p95_ms": sorted(t["total"] for t in times)[math.ceil(0.95 * len(times)) - 1]
        / 1e6,
    }


def study(data):
    reference = data["reference"]["proof"]
    output = {}
    pvalues = {}
    for name in panel.ARMS:
        d = data[name]
        rows = d["proof"]
        ev.check(len(reference) == len(rows) == panel.COUNT, "Missing evaluation items")
        arm = {
            "sha": d["verified"],
            "answers": answers(rows),
            "changes": moves(reference, rows),
            "rates": clocks(rows, d["timed"]),
            "subjects": {},
            "margin_lt1_1to4_ge4": margins(reference, rows),
        }
        arm["rates"]["relative"] = (
            output["reference"]["rates"]["seconds"] / arm["rates"]["seconds"]
            if name != "reference"
            else 1.0
        )
        for j, subject in enumerate(panel.SUBJECTS):
            sl = slice(j * panel.ROWS, (j + 1) * panel.ROWS)
            arm["subjects"][subject] = {
                **answers(rows[sl]),
                **moves(reference[sl], rows[sl]),
            }
        if name in ("parity", "packet"):
            m = arm["changes"]
            pvalues[name] = exact(m["gains"], m["losses"])
            arm["p"] = pvalues[name]
            arm["interval_975_pp"] = band(
                [
                    int(b["correct"]) - int(a["correct"])
                    for a, b in zip(reference, rows, strict=True)
                ]
            )
        output[name] = arm
    for name, p in holm(pvalues).items():
        output[name]["holm_p"] = p
    return {"selection": panel.DIGEST, "seed": SEED, "repeats": REPEATS, "arms": output}
