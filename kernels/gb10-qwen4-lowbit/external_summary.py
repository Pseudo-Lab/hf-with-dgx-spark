"""Check separate external quality comparisons using stored hashes and grades.

Recreate and grade external responses privately with --grade, then audit
the paired public files with standard Python only. External responses do
not contain reference logits. No equivalence to BF16 arithmetic is inferred.
"""

import argparse
import csv
import io
import json
from pathlib import Path

import community_summary as cs
import evidence as ev
import external_eval as run
import final_summary as fs
import grading
import holdout

ALLOWED = {"gguf-head", "gguf-q4", "vllm-7", "hibana-7", "hibana-fast-12"}
DEST = ev.OUT.parent / "external"


def drivers():
    return {
        **run.source(),
        **{
            p.name: run.sha(p)
            for p in map(Path, (__file__, grading.__file__, holdout.__file__))
        },
    }


def engine_settings(control, name):
    if name in cs.MODES:
        return {k: control[k] for k in ("provenance", "flags")}
    return control["setup"]


def grade(root, path):
    import community as c

    inputs = run.prepare(root)
    tok = c.AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    raw = ev.read(path)
    ev.check(
        raw["drivers"] == run.source()
        and raw["workload"] == run.engines.digest(inputs),
        "Changed driver or workload",
    )
    output = []
    for example, sample, question in zip(
        inputs, raw["samples"], holdout.questions(c.q), strict=True
    ):
        task, subject, idx, _, gold = question
        run.check(example, sample)
        ids = sample["output"]
        text = tok.decode(ids, skip_special_tokens=True)
        item = {
            "task": task,
            "subject": subject,
            "row": idx,
            "ids_sha256": sample["ids_sha256"],
            "output_sha256": run.engines.digest(ids),
            "length": len(ids),
            "eos": ids[-1] in ev.EOS,
            "total_ms": sample["total_ms"],
        }
        if task == "kmmlu":
            guess = grading.leading(text)
            item.update(
                letter=guess,
                correct=guess == gold,
                first=ids[0] == 32 + "ABCD".index(gold),
            )
        else:
            item.update(holdout.arithmetic(text, gold, item["eos"]))
        output.append(item)
    result = {
        "engine": raw["engine"],
        "setup": raw["setup"],
        "workload": raw["workload"],
        "drivers": drivers(),
        "input_ids": holdout.INPUT_SHA,
        "results": output,
    }
    result["verified"] = ev.fingerprint(result)
    return result


def row_valid(row, ref):
    task = row["task"]
    ev.check(
        all(row[k] == ref[k] for k in ("task", "subject", "row", "ids_sha256")),
        "Different test example",
    )
    ev.sha(row["output_sha256"])
    ev.check(
        type(row["length"]) is int
        and 0 < row["length"] <= holdout.LIMITS[task]
        and (row["length"] == holdout.LIMITS[task] or row["eos"])
        and ev.finite(row["total_ms"])
        and row["total_ms"] > 0,
        "Bad termination or duration",
    )
    flags = ["eos", "correct"]
    if task == "kmmlu":
        flags.append("first")
        ev.check(
            row["letter"] in ("A", "B", "C", "D", "other")
            and (not row["correct"] or row["letter"] != "other"),
            "Invalid letter grade",
        )
        keys = ["letter"]
    else:
        keys = []
        flags.extend(["tagged", "last_number"])
        ev.check(
            not row["correct"] or row["tagged"] and row["last_number"] and row["eos"],
            "Invalid numeric grade",
        )
        ev.check(not row["last_number"] or row["eos"], "Truncated last number")
    ev.check(all(type(row[k]) is bool for k in flags), "Invalid grade flags")
    if row["output_sha256"] == ref["output_sha256"]:
        ev.check(
            all(row[k] == ref[k] for k in ["length", *flags, *keys]),
            "Same output graded differently",
        )
    return row


def compare(actual, reference):
    rows = [row_valid(x, y) for x, y in zip(actual, reference, strict=True)]
    ev.check(
        len(rows) == 450
        and ev.fingerprint([x["ids_sha256"] for x in rows]) == holdout.INPUT_SHA,
        "Incomplete held-out inputs",
    )
    results = {}
    for task in holdout.LIMITS:
        ref = [x for x in reference if x["task"] == task]
        values = [x for x in rows if x["task"] == task]
        keys = ["correct"] + (
            ["first"] if task == "kmmlu" else ["tagged", "last_number"]
        )
        cost = fs.per_task(values, ref, sum(x["total_ms"] for x in values) / 1000)
        results[task] = {
            "count": len(values),
            "tokens": sum(x["length"] for x in values),
            "finished": sum(x["eos"] for x in values),
            "identical": sum(
                x["output_sha256"] == y["output_sha256"]
                for x, y in zip(ref, values, strict=True)
            ),
            **{k: ev.transitions(ref, values, k) for k in keys},
            "cost": cost,
        }
    matched = fs.bilingual(rows)
    results["paired_math"] = {
        **ev.transitions(fs.bilingual(reference), matched),
        **{
            key: sum(r[key] for r in matched)
            for key in ("ko_only", "en_only", "neither")
        },
    }
    return results


def audit(row, name, control, reference):
    cs.validate_mode(control, name, verify=True)
    ev.check(
        name in ALLOWED
        and row["engine"] == name
        and row["setup"] == engine_settings(control, name),
        "Changed external settings",
    )
    ev.check(
        row["drivers"] == drivers() and row["input_ids"] == holdout.INPUT_SHA,
        "Unknown evaluation source",
    )
    ev.sha(row["workload"])
    ev.check(
        row["verified"]
        == ev.fingerprint({k: v for k, v in row.items() if k != "verified"}),
        "Changed external record",
    )
    return compare(row["results"], reference["results"])


def export(folder, base, controls, records, *, write, complete):
    reference = ev.read(base / "reference.json")
    fs.audit(reference, reference, ev.read(records / "reference.json"), git=False)
    results = {}
    workload = None
    for f in sorted(folder.glob("*.json")):
        if f.name == "summary.json":
            continue
        name = f.stem
        ev.check(name in ALLOWED, "Unexpected external comparison")
        data = ev.read(f)
        if workload is None:
            workload = data["workload"]
        ev.check(data["workload"] == workload, "Compared different workload files")
        results[name] = audit(data, name, ev.read(controls / f.name), reference)
    ev.check(
        results and (not complete or results.keys() == ALLOWED),
        "Missing external trials",
    )
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "engine",
            "task",
            "count",
            "correct",
            "gained",
            "lost",
            "same_output",
            "finished",
            "tokens",
            "tokens_per_correct",
        ]
    )
    for name, entry in results.items():
        for task in holdout.LIMITS:
            r = entry[task]
            v = r["correct"]
            cost = r["cost"]["tokens_per_correct"]
            writer.writerow(
                [
                    name,
                    task,
                    r["count"],
                    v["correct"],
                    v["wrong_to_correct"],
                    v["correct_to_wrong"],
                    r["identical"],
                    r["finished"],
                    r["tokens"],
                    round(cost, 4) if cost is not None else "",
                ]
            )
    for f, content in [
        ("summary.json", json.dumps(results, indent=2, allow_nan=False) + "\n"),
        ("summary.csv", out.getvalue()),
    ]:
        path = folder / f
        if write:
            path.write_text(content)
        ev.check(path.read_text() == content, "Stale external summary")
    print("checked", len(results), "x 450 external grades")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=DEST)
    p.add_argument("--base", type=Path, default=fs.DEST)
    p.add_argument("--controls", type=Path, default=cs.OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--grade", nargs="+", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--complete", action="store_true")
    a = p.parse_args()
    if a.grade:
        if not a.root:
            p.error("Supply the original tokenization root")
        for path in a.grade:
            data = grade(a.root, path)
            mode = data["engine"]
            if mode not in ALLOWED:
                raise ValueError("Unplanned engine")
            ref = ev.read(a.base / "reference.json")
            audit(data, mode, ev.read(a.controls / f"{mode}.json"), ref)
            a.folder.mkdir(parents=True, exist_ok=True)
            destination = a.folder / f"{mode}.json"
            if a.write and not destination.exists():
                run.engines.write(destination, data)
            ev.check(ev.read(destination) == data, "Regraded result changed")
    export(a.folder, a.base, a.controls, a.records, write=a.write, complete=a.complete)
