"""Attribute changed first-token decisions over all 64 precision combinations."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import evidence as ev


def switch_mask(value):
    return [i for i in range(6) if value & 1 << i]


def scores(item):
    x, y = item["correct"], item["choice_correct"]
    free, choices = item["token_ids"], item["choices"]
    ev.tokens(free, 250)
    ev.sha(item["logits_sha256"])
    ev.check(
        len(choices) == len(x) == len(y) == 250
        and set(choices) <= set("ABCD")
        and set(x + y) <= set("01"),
        "Bad option string",
    )
    for t, c, a, b in zip(free, choices, x, y, strict=True):
        if 32 <= t < 36:
            ev.check(c == "ABCD"[t - 32] and a == b, "Inconsistent choice")
        else:
            ev.check(a == "0", "Non-option marked correct")
    ev.check(ev.finite(item["mean_kl"]) and item["mean_kl"] >= 0, "KL")
    return {
        "first": x.count("1"),
        "choice": y.count("1"),
        "other": sum(not 32 <= t < 36 for t in free),
        "mean_kl": item["mean_kl"],
    }


def effects(values, i):
    # Shapley marginal for each score, averaged across all 6! possible orders.
    rows = []
    for mask in range(64):
        if mask & (1 << i):
            continue
        c = mask.bit_count()
        p = 1 / (6 * math.comb(5, c))
        rows.append((p, values[mask + (1 << i)] - values[mask]))
    return {
        "alone": values[1 << i] - values[0],
        "last": values[63] - values[63 - (1 << i)],
        "average": math.fsum(p * v for p, v in rows),
        "min": min(v for _, v in rows),
        "max": max(v for _, v in rows),
    }


def summary(data, folder):
    groups = data["groups"]
    ev.check(groups == ["head", "ple", "gdn", "qsa", "hc", "experts"], "Group order")
    variants = data["variants"]
    ev.check(
        data["verified"] == ev.fingerprint(variants), "Incomplete or changed experiment"
    )
    ev.check(set(variants) == set(map(str, range(64))), "Factorial design")
    ev.check(data["revision"] == ev.REVISION and data["gpu"] == "NVIDIA GB10", "Stack")
    ev.check(
        data["sources"]["isolate.py"]
        == hashlib.sha256((ev.HERE / "isolate.py").read_bytes()).hexdigest(),
        "Source mismatch",
    )
    ev.check(set(data["controls"]) <= {"0", "34", "47", "63"}, "Unexpected control")
    for mask in (0, 34, 63):
        ev.check(
            data["controls"][str(mask)]
            == {0: "lossless-plus", 34: "balanced", 63: "compact-fast"}[mask],
            "Missing control",
        )
    for k, name in data["controls"].items():
        rec = ev.read(folder / (name + ".json"))
        items = rec["quality"]["kmmlu"]
        ev.check(
            data["inputs"] == ev.fingerprint([r["ids_sha256"] for r in items]),
            "Prompt mismatch",
        )
        v = variants[k]
        ev.check(
            v["token_ids"] == [r["token_id"] for r in items]
            and v["choices"] == "".join(r["choice"] for r in items),
            "Unstable control",
        )
        for key in ("correct", "choice_correct"):
            ev.check(
                v[key] == "".join(str(int(r[key])) for r in items), "Unstable grading"
            )
    subjects = [r["subject"] for r in items]
    ev.check(
        len(subjects) == 250 and all(subjects.count(s) == 50 for s in ev.SUBJECTS),
        "Subject allocation",
    )
    rows = [scores(variants[str(m)]) for m in range(64)]
    # The keyed option for a question must be consistent across all variants,
    # even if its letter can only be determined by elimination.
    for i in range(250):
        candidates = set("ABCD")
        for v in variants.values():
            letter = v["choices"][i]
            if v["choice_correct"][i] == "1":
                candidates.intersection_update([letter])
            else:
                candidates.discard(letter)
        ev.check(candidates, "Conflicting labels across variants")
    ev.check(rows[0]["mean_kl"] == 0, "Original control")
    result = {
        "groups": {},
        "conditions": [
            {"lossy": [groups[i] for i in switch_mask(mask)], **row}
            for mask, row in enumerate(rows)
        ],
    }
    for key in rows[0]:
        values = [r[key] for r in rows]
        estimates = {name: effects(values, i) for i, name in enumerate(groups)}
        ev.check(
            math.isclose(
                sum(s["average"] for s in estimates.values()),
                values[63] - values[0],
                abs_tol=1e-10,
            ),
            "Incomplete attribution",
        )
        for name, part in estimates.items():
            result["groups"].setdefault(name, {})[key] = part
    for i, name in enumerate(groups):
        by_subject = {}
        for subject in ev.SUBJECTS:
            indices = [j for j, s in enumerate(subjects) if s == subject]
            by_subject[subject] = {}
            for metric, field in (("first", "correct"), ("choice", "choice_correct")):
                values = [
                    sum(variants[str(m)][field][j] == "1" for j in indices)
                    for m in range(64)
                ]
                by_subject[subject][metric] = effects(values, i)["average"]
        for key in ("first", "choice"):
            ev.check(
                math.isclose(
                    sum(v[key] for v in by_subject.values()),
                    result["groups"][name][key]["average"],
                    abs_tol=1e-10,
                ),
                "Missing subject",
            )
        result["groups"][name]["subjects"] = by_subject
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    out = summary(ev.read(args.path), args.records)
    path = args.path.with_name("sensitivity.json")
    if args.write:
        path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    else:
        ev.check(out == ev.read(path), "Stale report")
    for name, metrics in out["groups"].items():
        print(
            name,
            *(
                f"{metric}={s['average']:+.4f}"
                for metric, s in metrics.items()
                if metric != "subjects"
            ),
        )
