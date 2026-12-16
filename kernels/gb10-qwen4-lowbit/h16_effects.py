"""Separate formatted answers from changes in the first A/B/C/D logits.

The group where both answers are readable is chosen after generation.
Compare the paired inputs in full before reporting that descriptive split.
"""

import argparse
import json
from pathlib import Path

import answer_effects
import evidence as ev
import final_summary
import parity_inventory as inv
import parity_model_check as model

GROUPS = ("both", "before_only", "after_only", "neither")


def partition(old, new):
    result = {}
    aligned = list(zip(old, new, strict=True))
    ev.check(len(aligned) == 250, "Expected 250 paired questions")
    for x, y in aligned:
        ev.check(
            all(x[k] == y[k] for k in ("subject", "row"))
            and (x.get("ids_sha256") == y.get("ids_sha256")),
            "Unpaired inputs",
        )
        for row in (x, y):
            ev.check(
                row["letter"] in ("A", "B", "C", "D", "other")
                and type(row["correct"]) is bool
                and (row["letter"] != "other" or not row["correct"]),
                "Invalid grade",
            )
        if x["letter"] == y["letter"]:
            ev.check(x["correct"] == y["correct"], "Changed grade for same option")
        ev.check(
            not (x["correct"] and y["correct"] and x["letter"] != y["letter"]),
            "Two correct labels for one question",
        )
    for key, mask in zip(
        GROUPS,
        ((True, True), (True, False), (False, True), (False, False)),
        strict=True,
    ):
        rows = [
            (x, y)
            for x, y in aligned
            if (x["letter"] != "other", y["letter"] != "other") == mask
        ]
        result[key] = {
            "n": len(rows),
            "old": sum(x["correct"] for x, y in rows),
            "new": sum(y["correct"] for x, y in rows),
            "gained": sum(y["correct"] and not x["correct"] for x, y in rows),
            "lost": sum(x["correct"] and not y["correct"] for x, y in rows),
        }
    ev.check(sum(row["n"] for row in result.values()) == 250, "Incomplete partition")
    return result


def study(records, previous, folder, *, refit=None, w3=False):
    reference = ev.read(records / "reference.json")
    labels = ev.read(previous / "reference.json")
    original = ev.read(records / "lossless-plus-answers.json")
    natural = original["answers"]
    base = ev.read(records / "lossless-plus.json")
    ev.validate(base, reference)
    ev.continuations(original, base, original)
    staged = {"reference": (natural, labels)}
    final_summary.audit(labels, labels, reference, False)
    paths = {k: folder for k in inv.NAMES}
    if refit is not None:
        paths["refit-w3" if w3 else "polish-h16"] = refit
    for name, root in paths.items():
        control = ev.read(root / (name + ".json"))
        run = ev.read(root / (name + "-answers.json"))
        panel = ev.read(root / "answers450" / (name + ".json"))
        ev.check(control["profile"] == name, "Wrong profile")
        ev.validate(control, reference)
        ev.continuations(run, control, original)
        final_summary.audit(panel, labels, control, False)
        staged[name] = run["answers"], panel
    out = {}
    pairs = [("reference", inv.BASE), ("reference", inv.CODED), (inv.BASE, inv.CODED)]
    if refit is not None:
        name, target = (inv.BASE, "refit-w3") if w3 else (inv.CODED, "polish-h16")
        pairs.extend((k, target) for k in ("reference", name))
    for old, new in pairs:
        first, a = staged[old]
        second, b = staged[new]
        left, right = (
            [r for r in z["results"] if r["task"] == "kmmlu"] for z in (a, b)
        )
        dev = partition(first, second)
        test = partition(left, right)
        out[old + "->" + new] = {
            "before": a["verified"],
            "after": b["verified"],
            "development": dev,
            "kmmlu": test,
            "choice_margin": answer_effects.margin(list(zip(left, right, strict=True))),
        }
    return out


def report(records, previous, folder, *, refit=None, w3=False, write=False):
    path = (refit or folder) / "readability.json"
    data = study(records, previous, folder, refit=refit, w3=w3)
    result = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if write:
        path.write_text(result)
    ev.check(
        path.read_bytes() == result.encode(), "Changed answer or margin statistics"
    )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--previous", type=Path, default=final_summary.DEST)
    p.add_argument("--folder", type=Path, default=model.OUT)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--w3", nargs="?", type=Path, const=ev.OUT.parent / "w3-refit")
    group.add_argument(
        "--refit", nargs="?", type=Path, const=ev.OUT.parent / "h16-refit"
    )
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    print(
        "Verified contrasts",
        len(
            report(
                a.records,
                a.previous,
                a.folder,
                refit=(a.w3 or a.refit),
                w3=a.w3 is not None,
                write=a.write,
            )
        ),
    )
