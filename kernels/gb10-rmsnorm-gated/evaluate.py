"""Reproduce the precision interventions and paired answer checks on GB10."""

import argparse
import hashlib
import json
from math import comb
from pathlib import Path

import torch

import benchmark_model as b
import quality as q
from diagnose import check_changes, diagnose, exam_changes


def paired(rows, key="correct"):
    flags = [(r["baseline"][key], r["triton"][key]) for r in rows]
    return {
        "n": len(flags),
        "baseline": sum(a for a, _ in flags),
        "triton": sum(t for _, t in flags),
        "lost": sum(a and not t for a, t in flags),
        "gained": sum(t and not a for a, t in flags),
    }


def breakdown(rows, field):
    return {
        k: paired([r for r in rows if r[field] == k])
        for k in sorted({r[field] for r in rows})
    }


def exact_mcnemar(counts):
    # Under the paired null the two directions are equally likely.
    n = counts["lost"] + counts["gained"]
    k = min(counts["lost"], counts["gained"])
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def summarize(folder, reference):
    ref = json.loads(reference.read_bytes())
    answers = json.loads((folder / "answers.json").read_bytes())["cases"]
    diag = json.loads((folder / "diagnosis.json").read_bytes())
    prefixes = {}
    for name in b.PROMPTS:
        case = ref["cases"][name]
        prefixes[name] = {}
        for mode in b.MODES:
            ids = case["output_token_ids"][case["pairs"][0][mode]["output"]]
            prefixes[name][mode] = answers[name][mode]["prefix_ids"] == ids
        if diag[name]["local"]["counts"]["calls"] != 30 * 32:
            raise ValueError("Incomplete trace")
    exam = [json.loads(s) for s in (folder / "kmmlu.jsonl").read_text().splitlines()]
    changes = json.loads((folder / "exam_changes.json").read_bytes())
    selected = [
        r
        for r in exam
        if any(
            r["baseline"][k] != r["triton"][k] for k in ("correct", "choice_correct")
        )
    ]
    for item, repeat in zip(selected, changes, strict=True):
        if (item["subject"], item["row"]) != (repeat["subject"], repeat["row"]):
            raise ValueError("Missing diagnostic case")
        for mode in b.MODES:
            if any(
                item[mode][k] != repeat["runs"][mode][k] for k in ("scores", "token")
            ):
                raise ValueError("Exam predictions did not reproduce")
    checks = [json.loads(s) for s in (folder / "checks.jsonl").read_text().splitlines()]
    # Verify both the sampled IDs and the scores against the pinned answer key.
    for row, (subject, idx, _, gold) in zip(exam, q.questions(), strict=True):
        if (row["subject"], row["row"]) != (subject, idx):
            raise ValueError("Unexpected KMMLU row")
        for mode in b.MODES:
            r = row[mode]
            if r["correct"] != (r["token"] == gold) or r["choice_correct"] != (
                r["choice"] == gold
            ):
                raise ValueError("Incorrect KMMLU grade")
    for row, (task, prompt, expected) in zip(checks, q.exercises(), strict=True):
        if (row["task"], row["prompt"], row["expected"]) != (task, prompt, expected):
            raise ValueError("Unexpected JSON exercise")
        for mode in b.MODES:
            r = row[mode]
            if r["correct"] != (r["eos"] and q.exact_array(r["text"], expected)):
                raise ValueError("Incorrect JSON grade")
    return {
        "model": b.MODEL,
        "revision": b.REVISION,
        "kernel": ref["kernel"],
        "generation_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "prefix_matches": prefixes,
        "kmmlu": {
            "dataset": q.DATASET,
            "revision": q.DATA_REV,
            "first_token": paired(exam),
            "first_token_exact_p": exact_mcnemar(paired(exam)),
            "by_subject": breakdown(exam, "subject"),
            "restricted_to_letters": paired(exam, "choice_correct"),
            "restricted_exact_p": exact_mcnemar(paired(exam, "choice_correct")),
            "different_answers": sum(
                r["baseline"]["token"] != r["triton"]["token"] for r in exam
            ),
            "invalid": {
                m: sum(r[m]["token"] == "other" for r in exam) for m in b.MODES
            },
        },
        "json": {
            "overall": paired(checks),
            "by_task": breakdown(checks, "task"),
            "different_text": sum(
                r["baseline"]["text"] != r["triton"]["text"] for r in checks
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    b.replay_sequences(args.reference, 32)
    if not args.summary_only:
        args.out.mkdir(parents=True, exist_ok=False)
        model, tokenizer, select, _ = b.load_runtime()
        q.answers(model, tokenizer, select, args.out)
        q.kmmlu(model, tokenizer, select, args.out)
        diagnose(model, tokenizer, select, args.out, args.reference)
        q.checks(model, tokenizer, select, args.out)
        exam_changes(model, tokenizer, select, args.out)
        check_changes(model, tokenizer, select, args.out)
        del model, select
        torch.cuda.empty_cache()
    summary = summarize(args.out, args.reference)
    q.save(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
