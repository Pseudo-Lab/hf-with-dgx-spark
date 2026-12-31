"""Paired, disjoint evaluation of Qwen 4 answer quality. Defaults to CPU-only checks."""

import argparse
import csv
import io
import json
import re
from pathlib import Path
from statistics import median

import evidence as ev
import holdout
import summarize
import trace_check

DEST = ev.OUT.parent / "holdout"
EXPERIMENT = {"wiki_trace.py", "final_eval.py", "holdout.py", "grading.py"}


def bilingual(rows):
    matches = {}
    for row in rows:
        if row["task"] != "kmmlu":
            matches.setdefault(row["row"], {})[row["task"]] = row["correct"]
    ev.check(
        len(matches) == 100 and all(set(x) == {"ko", "en"} for x in matches.values()),
        "Missing translation",
    )
    return [
        {
            "correct": entry["ko"] and entry["en"],
            "neither": not entry["ko"] and not entry["en"],
            "ko_only": entry["ko"] and not entry["en"],
            "en_only": entry["en"] and not entry["ko"],
        }
        for _, entry in sorted(matches.items())
    ]


def per_task(rows, baseline, elapsed):
    """Charge all workload tokens and generation seconds, including failures.

    A successful answer is defined by the original protocol. Report only
    descriptive rates for this finite set. Time includes streaming the
    entire vocabulary to the audit code, so this is not serving latency.
    """
    task = rows[0]["task"]
    ev.check(task in holdout.LIMITS, "Unknown task")
    wrong = {"truncated": 0, "format": 0, "answer": 0}
    lost = wrong.copy()
    for row, ref in zip(rows, baseline, strict=True):
        ev.check(
            (row["task"], row["ids_sha256"]) == (task, ref["ids_sha256"])
            and ref["task"] == task,
            "Unpaired cost analysis",
        )
        if row["correct"]:
            continue
        if not row["eos"]:
            reason = "truncated"
        elif row["letter"] == "other" if task == "kmmlu" else not row["tagged"]:
            reason = "format"
        else:
            reason = "answer"
        wrong[reason] += 1
        lost[reason] += int(ref["correct"])
    count = len(rows)
    good = sum(r["correct"] for r in rows)
    total = sum(r["length"] for r in rows)
    old = sum(r["length"] for r in baseline)
    old_good = sum(r["correct"] for r in baseline)
    return {
        "tokens_per_request": total / count,
        "tokens_per_correct": total / good if good else None,
        "seconds_per_correct": elapsed / good if good else None,
        "cost_ratio": total * old_good / (old * good) if good and old_good else None,
        "length_ratio": total / old,
        "errors": wrong,
        "lost": lost,
    }


def audit(data, base, control, git):
    name = data["profile"]
    trace_check.environment(data, control)
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Changed evaluation",
    )
    ev.check(
        name in summarize.ALL
        and name == control["profile"]
        and data["study_traces"] == ev.fingerprint(control["traces"]),
        "Unpaired model",
    )
    protocol = data["protocol"]
    ev.check(
        protocol["seed"] == holdout.SEED
        and protocol["inputs"] == holdout.INPUT_SHA
        and protocol["counts"] == holdout.COUNTS
        and protocol["limits"] == holdout.LIMITS
        and protocol["ko"] == list(holdout.KOREAN)
        and protocol["en"] == list(holdout.ENGLISH)
        and protocol["kmmlu"]
        == ["HAERAE-HUB/KMMLU", "d61b3f19e552c576bf5960dd24289763edc36a88"],
        "Changed held-out task",
    )
    mode = data["engine"]
    ev.check(
        mode == "native"
        if name == "reference"
        else mode
        in {
            "classic",
            "stream",
            "mtp1",
            "mtp2",
            "mtp3",
            "dfauto",
            *[f"df{d}" for d in range(1, 8)],
        },
        "Unknown decoder",
    )
    if mode.startswith("df"):
        ev.check(
            data["draft_sha256"]
            == "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
            "Unpinned draft",
        )
    builds = data["build"]
    need = {ev.HERE.name, summarize.ATTN.name}
    if name != "reference":
        need.add(summarize.RMS.name)
    ev.check(set(builds) == need, "Missing kernel version")
    for metadata in builds.values():
        for part in ("kernel", "kernel-builder"):
            ev.check(
                metadata[part]["dirty"] is False
                and re.fullmatch("[0-9a-f]{40}", metadata[part]["commit"]),
                "Dirty build",
            )
    origin = builds[ev.HERE.name]["kernel"]["commit"]
    ev.check(set(protocol["sha256"]) == EXPERIMENT, "Evaluation scripts")
    expected = {
        "accuracy.py",
        "study.py",
        "record.py",
        "budgets.py",
        "plans.py",
        "verify_weights.py",
        *summarize.SOURCES,
    }
    ev.check(set(data["sources"]) == expected, "Incomplete dependency list")
    for file, digest in (protocol["sha256"] | data["sources"]).items():
        ev.sha(digest)
        path = summarize.SOURCES.get(file, ev.HERE) / file
        if git:
            ev.check(
                digest == summarize.historical(origin, path),
                f"Source changed at {file}",
            )
    rows, seconds = data["results"], data["seconds"]
    ev.check(
        len(rows) == len(seconds) == 450
        and all(ev.finite(t) and t > 0 for t in seconds),
        "Unmeasured requests",
    )
    calculated = holdout.validate(data, base)
    ev.check(calculated == data["summary"], "Stale held-out results")
    for row in rows:
        if row["task"] == "kmmlu":
            ev.check(
                len(row["option_logits"]) == 4
                and all(ev.finite(v) for v in row["option_logits"]),
                "Option logits",
            )
            ev.check(
                row["letter"] in {"other", *list("ABCD")}
                and (not row["correct"] or row["letter"] != "other"),
                "Graded an absent answer",
            )
            flags = ("first", "choice")
        else:
            flags = ("last_number", "tagged")
        ev.check(all(type(row[k]) is bool for k in flags), "Invalid grading field")
    for kind, s in calculated.items():
        durations = [t for x, t in zip(rows, seconds, strict=True) if x["task"] == kind]
        s["requests"] = len(durations)
        s["seconds"] = sum(durations)
        s["cost"] = per_task(
            [x for x in rows if x["task"] == kind],
            [x for x in base["results"] if x["task"] == kind],
            s["seconds"],
        )
        ev.check(
            sum(s["cost"]["lost"].values()) == s["correct"]["correct_to_wrong"],
            "Lost-answer counts",
        )
        s["median_ms"] = median(durations) * 1000
        s["logits"] = s["tokens"] * ev.V
        s["same_full_logits"] = sum(
            b["logits_sha256"] == x["logits_sha256"]
            for x, b in zip(rows, base["results"], strict=True)
            if x["task"] == kind
        )
    pairs = bilingual(rows)
    return {
        "engine": mode,
        "tasks": calculated,
        "paired_math": {
            **ev.transitions(bilingual(base["results"]), pairs),
            **{
                key: sum(p[key] for p in pairs)
                for key in ("neither", "ko_only", "en_only")
            },
        },
    }


def regrade(root, private, data):
    # Extra check for the measuring machine. It keeps the generated sequences
    # private. The public bundle contains only output hashes and grade fields.
    from transformers import AutoTokenizer

    import accuracy
    import grading

    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    samples = ev.read(private / "holdout" / (data["profile"] + ".json"))
    for row, output, question in zip(
        data["results"], samples, holdout.questions(accuracy.q), strict=True
    ):
        kind, subject, index, prompt, gold = question
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            enable_thinking=False,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )["input_ids"]
        ev.check(
            (row["task"], row["subject"], row["row"], row["ids_sha256"])
            == (kind, subject, index, accuracy.digest(ids)),
            "Unpaired input",
        )
        ev.tokens(output, row["length"])
        ev.check(
            accuracy.digest(output) == row["output_sha256"]
            and row["eos"] == (output[-1] in ev.EOS)
            and not set(output[:-1]).intersection(ev.EOS),
            "Incorrect output",
        )
        text = tok.decode(output, skip_special_tokens=True)
        if kind == "kmmlu":
            option = "ABCD"[max(range(4), key=row["option_logits"].__getitem__)]
            letter = grading.leading(text)
            ev.check(
                (
                    letter,
                    letter == gold,
                    output[0] == 32 + "ABCD".index(gold),
                    option == gold,
                )
                == (row["letter"], row["correct"], row["first"], row["choice"]),
                "Incorrect KMMLU score",
            )
        else:
            grades = holdout.arithmetic(text, gold, row["eos"])
            ev.check(
                all(row[k] == v for k, v in grades.items()),
                "Incorrect arithmetic score",
            )


def report(folder, records, git, root=None, private=None):
    base = ev.read(folder / "reference.json")
    results = {}
    for path in sorted(folder.glob("*.json")):
        if path.name == "summary.json":
            continue
        data = ev.read(path)
        ev.check(
            data["profile"] == path.stem and path.stem in summarize.ALL,
            "Mislabeled result",
        )
        if root is not None:
            regrade(root, private, data)
        results[path.stem] = audit(data, base, ev.read(records / path.name), git)
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "profile",
            "decoder",
            "task",
            "n",
            "correct",
            "gained",
            "lost",
            "same_output",
            "same_logits",
            "eos",
            "tokens",
            "total_seconds",
            "median_ms",
            "tokens_per_correct",
            "seconds_per_correct",
            "token_cost_vs_reference",
            "wrong_truncated",
            "wrong_format",
            "wrong_answer",
        ]
    )
    for name, record in results.items():
        for task, stats in record["tasks"].items():
            success = stats["correct"]
            writer.writerow(
                [
                    name,
                    record["engine"],
                    task,
                    stats["requests"],
                    success["correct"],
                    success["wrong_to_correct"],
                    success["correct_to_wrong"],
                    stats["same_output"],
                    stats["same_full_logits"],
                    stats["finished"],
                    stats["tokens"],
                    round(stats["seconds"], 4),
                    round(stats["median_ms"], 3),
                    *[
                        round(stats["cost"][k], 4)
                        if stats["cost"][k] is not None
                        else ""
                        for k in (
                            "tokens_per_correct",
                            "seconds_per_correct",
                            "cost_ratio",
                        )
                    ],
                    *[
                        stats["cost"]["errors"][k]
                        for k in ("truncated", "format", "answer")
                    ],
                ]
            )
    return {
        "summary.json": json.dumps(results, indent=2, allow_nan=False) + "\n",
        "summary.csv": stream.getvalue(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", nargs="?", type=Path, default=DEST)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--regrade", type=Path, nargs=2, metavar=("ROOT", "PRIVATE"))
    a = cli.parse_args()
    contents = report(a.folder, a.records, a.git, *(a.regrade or (None, None)))
    for name, text in contents.items():
        path = a.folder / name
        if a.write:
            path.write_text(text)
        ev.check(path.read_bytes() == text.encode(), "Stale evaluation report")
    print(contents["summary.csv"], end="")
