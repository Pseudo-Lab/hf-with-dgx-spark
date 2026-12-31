"""Check the locked Korean operator contrast and the paired W3 replay."""

import argparse
import json
from pathlib import Path

import add_operator as task
import addition
import addition_check as base
import evidence as ev

OUT = base.OUT.parent / "add-operator"
PLAN = "57d3cb3581a63b9ad9373d86782b713051227bfc22c9867d1e8206e99770a26e"
TEXT = "3abec131282fbb54f259667ca038f21d3ab538436b5a7888d9f8359a0cb86280"
REVISION = "42956e408f8bcf53cd92f30a21edfc48f869b321"
SOURCES = base.SOURCES | {"add_operator.py", "operator_check.py", "operator_run.py"}
prior = base.prior
OPTIONS = base.OPTIONS
TRIALS = ("vectors",)
questions = task.cells


def prompt(values):
    return task.prompt(*values)


def expected(values):
    return sum(values[:2])


def ids(values):
    a, b = task.pair(*values)
    row = addition.ids(base.ANCHOR, a, b)
    if values[2].endswith("symbol"):
        row[18:20] = [478]
    return row


def validate_inputs(cells, prompts):
    ev.check(len(cells) == 512 and ev.fingerprint(cells) == PLAN, "Different operands")
    ev.check(ev.fingerprint([prompt(v) for v in cells]) == TEXT, "Different wording")
    ev.check(prompts == [ids(v) for v in cells], "Different encoding or order")


def config(name):
    ev.check(name == "vectors", "Use the vector layout")
    return base.config(name) | {"mixed_panel": True}


def panel_names():
    return [
        op
        for i in range(40)
        for op in (
            ("" if i % 4 == 3 else "z_") + "panel_i8_mixed_2048_32",
            "panel_i8_mixed_4096_32",
        )
    ]


def queue(key, d, serial):
    base.queue(key, d, serial, mixed=True)
    ev.check(d["capture"]["panels"] == panel_names(), "Unexpected signed panel capture")


def changes(old, new):
    ev.check(len(old) == len(new) and len(old) > 0, "Unequal matched groups")
    return {
        "gained": sum(not x and y for x, y in zip(old, new, strict=True)),
        "lost": sum(x and not y for x, y in zip(old, new, strict=True)),
    }


def summarize(cells, outcomes):
    by = dict(zip(cells, outcomes, strict=True))
    table = {}
    for x in (*task.LEFT, None):
        pairs = [(a, b) for a, b, t in cells if t == "word" and (x is None or x == a)]
        panel = {}
        control = [by[a, b, "word"] for a, b in pairs]
        for name in task.NAMES:
            rows = [by[a, b, name] for a, b in pairs]
            ev.check(len(rows) == (16 if x is not None else 128), "Incomplete contrast")
            v = base.tally(rows)
            for k in ("strict", "numeric"):
                v[k + "_vs_word"] = changes(
                    [r[k] for r in control], [r[k] for r in rows]
                )
            panel[name] = v
        table[str(x) if x is not None else "all"] = panel
    return table


def audit_one(d, name, refs, git):
    base.protocol(
        d,
        name,
        refs,
        git,
        plan=PLAN,
        revision=REVISION,
        sources=SOURCES,
        document="operator-plan.md",
    )
    cells = questions()
    validate_inputs(cells, d["inputs"])
    outcomes = [
        base.score(*task.pair(*v), item, length=len(t))
        for v, item, t in zip(cells, d["serial"], d["inputs"], strict=True)
    ]
    keys = {"vectors", "vectors-reverse"} if name == prior.W3 else set()
    ev.check(set(d["queue"]) == keys, "Missing queue")
    gold = [x["proof"] for x in d["serial"]]
    for k in keys:
        queue(k, d["queue"][k], gold)
    tokens = sum(r["tokens"] for r in gold)
    return {
        "all": base.tally(outcomes),
        "tokens": tokens,
        "logits": tokens * ev.V,
        "tables": summarize(cells, outcomes),
        "strict_errors": [j for j, v in enumerate(outcomes) if not v["strict"]],
    }, outcomes


def audit(a):
    result = {}
    builds = set()
    for name in prior.PROFILES:
        d = ev.read(a.folder / (name + ".json"))
        refs = prior.code.fidelity.reference(a, name)
        record, outcomes = audit_one(d, name, refs, a.git)
        builds.add(ev.fingerprint(d["build"]))
        if name == prior.REF:
            truth, gold = outcomes, d["serial"]
        if name == prior.EXACT:
            ev.check(gold == d["serial"], "Lossless serial mismatch")
        pairs = list(zip(gold, d["serial"], strict=True))
        record.update(
            changed=sum(x["ids"] != y["ids"] for x, y in pairs),
            first_changed=sum(x["ids"][0] != y["ids"][0] for x, y in pairs),
        )
        for k in ("strict", "numeric"):
            record[k + "_vs_reference"] = changes(
                [v[k] for v in truth], [v[k] for v in outcomes]
            )
        result[name] = record
    ev.check(len(builds) == 1, "Mixed builds")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    OPTIONS(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(a)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Stale Korean arithmetic contrast")
    print("Operator contrasts", {k: v["all"] for k, v in result.items()})


if __name__ == "__main__":
    main()
