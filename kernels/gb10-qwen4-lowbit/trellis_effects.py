"""Paired Qwen4 answer changes at two calibration-free budgets below 3 bits.

Compare one answer per question. The four conversion orders are repeated
measurements of the same tensors and must not increase the sample size.
"""

import argparse
import json
from pathlib import Path

import evidence as ev
import h16_margins as margins
import paired
import plans
import summarize
import trellis_chart
import trellis_fit_check as load

BASE = "reference"
CONTROL = "channel-3"
TEST = load.PROFILE
METRICS = {
    "first": ("kmmlu", "token_id", "correct"),
    "restricted": ("kmmlu", "choice", "choice_correct"),
    "json": ("checks", "output", "correct"),
}
SEED = 731827


def contrast(old, new, metric):
    panel, answer, key = METRICS[metric]
    a, b = old[panel], new[panel]
    n = len(a)
    sizes = [50] * 5 if panel == "kmmlu" else [8] * 4
    ev.check(n == len(b) == sum(sizes), "Missing paired questions")
    rows = list(zip(a, b, strict=True))
    if panel == "kmmlu":
        rows.sort(key=lambda ab: (ab[0]["subject"], ab[0]["row"]))
        ev.check(
            len({(x["subject"], x["row"]) for x, y in rows}) == 250
            and len({rows[i][0]["subject"] for i in range(0, n, 50)}) == 5
            and all(
                rows[i][0]["subject"] == rows[i + 49][0]["subject"]
                for i in range(0, n, 50)
            ),
            "Different subject strata",
        )
    else:
        rows.sort(key=lambda ab: (ab[0]["task"], ab[0]["ids_sha256"]))
        ev.check(
            len({x["ids_sha256"] for x in a}) == n
            and len({rows[i][0]["task"] for i in range(0, n, 8)}) == 4
            and all(
                rows[i][0]["task"] == rows[i + 7][0]["task"] for i in range(0, n, 8)
            ),
            "Duplicated JSON check or task imbalance",
        )
    for x, y in rows:
        fields = ("subject", "row") if panel == "kmmlu" else ("task",)
        ev.check(
            all(x[k] == y[k] for k in (*fields, "ids_sha256"))
            and type(x[key]) is bool
            and type(y[key]) is bool
            and (x[answer] != y[answer] or x[key] == y[key]),
            "Changed input or grade",
        )
    changes = [int(y[key]) - int(x[key]) for x, y in rows]
    samples = [
        sum(changes[i] for i in draw) * 100 / n
        for draw in paired.draws(sizes, paired.REPEATS, SEED)
    ]
    data = ev.transitions(a, b, key)
    delta = sum(changes)
    ev.check(
        data["wrong_to_correct"] - data["correct_to_wrong"] == delta, "Changed count"
    )
    return {
        **data,
        "n": n,
        "before": data["correct"] - delta,
        "delta_pp": 100 * delta / n,
        "interval_pp": paired.interval(samples),
        "different": sum(x[answer] != y[answer] for x, y in rows),
        "unchanged_logits": sum(
            x["logits_sha256"] == y["logits_sha256"] for x, y in rows
        ),
    }


def ranks(old, new):
    groups = {
        k: {
            "n": 0,
            "bound": 0,
            "flips": 0,
            "changed_token": 0,
            "lost": 0,
            "gained": 0,
            "token_only": 0,
        }
        for k in margins.BINS
    }
    for x, y in zip(old["kmmlu"], new["kmmlu"], strict=True):
        b, safe, flip = margins.decision(x, y)
        d = groups[margins.BINS[b]]
        d["n"] += 1
        d["bound"] += safe
        d["flips"] += flip
        changed = x["token_id"] != y["token_id"]
        d["changed_token"] += changed
        d["token_only"] += changed and not flip
        d["lost"] += x["choice_correct"] and not y["choice_correct"]
        d["gained"] += y["choice_correct"] and not x["choice_correct"]
    return groups


def compare(a, b):
    data = {k: contrast(a, b, k) for k in METRICS}
    # Exploratory adjustment within each pair, over the three reported tests.
    p = paired.holm([r["mcnemar_p"] for r in data.values()])
    for row, adj in zip(data.values(), p, strict=True):
        row["holm_p"] = adj
    groups = ranks(a, b)
    restricted = data["restricted"]
    for field, key in (
        ("flips", "different"),
        ("gained", "wrong_to_correct"),
        ("lost", "correct_to_wrong"),
    ):
        ev.check(
            sum(d[field] for d in groups.values()) == restricted[key],
            "Inconsistent margin summary",
        )
    return {"answers": data, "margin": groups}


def audit(folder, records, git):
    check = load.audit(records, folder, git)
    ref = ev.read(records / (BASE + ".json"))
    ctrl = ev.read(records / (CONTROL + ".json"))
    alt = ev.read(folder / "0.json")
    ev.validate(ref, ref)
    ev.validate(ctrl, ref)
    summarize.sources(ctrl, git)
    ev.check(
        ctrl["profile"] == CONTROL
        and ref["profile"] == BASE
        and (ctrl["options"], ctrl["storage"]) == plans.layout(CONTROL, records),
        "Unexpected control",
    )
    q = {BASE: ref["quality"], CONTROL: ctrl["quality"], TEST: alt["quality"]}
    ev.check(
        check["quality"] == ev.quality(q[TEST], q[BASE]), "Not a matched conversion"
    )
    budgets = {}
    for name in (CONTROL, TEST):
        options, b = plans.layout(name, records)
        flat = [v for pair in options["bits"] for v in pair]
        ev.check(
            options["ple_bits"] == 2
            and b["model_bpw"] <= 3
            and len(flat) == 80
            and set(flat) == {2, 3}
            and options["dense"] == "hybrid",
            "Different 3-bit budget",
        )
        budgets[name] = {
            **{k: b[k] for k in ("model_bpw", "model_bytes")},
            "group": options["group"],
            "w2": flat.count(2),
            "w3": flat.count(3),
        }
    return {
        "combined": check["combined"],
        "seed": SEED,
        "repeats": paired.REPEATS,
        "budgets": budgets,
        "quality": {k: ev.fingerprint(v) for k, v in q.items()},
        "pairs": {
            f"{a}/{b}": compare(q[a], q[b])
            for a, b in ((CONTROL, TEST), (BASE, CONTROL), (BASE, TEST))
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=load.OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    result = audit(a.folder, a.records, a.git)
    evidence = a.folder / "answers.json"
    body = json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n"
    image = a.folder / "answers.svg"
    svg = trellis_chart.render(result).encode()
    if a.write:
        evidence.write_bytes(body.encode())
        image.write_bytes(svg)
    ev.check(image.read_bytes() == svg, "Changed three-bit chart")
    ev.check(evidence.read_bytes() == body.encode(), "Changed answer comparisons")
    print(result["pairs"][CONTROL + "/" + TEST]["answers"])
