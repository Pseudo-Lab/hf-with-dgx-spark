"""Reconcile end-user greedy call times with the fixed, separately graded panel."""

import argparse
import csv
import io
import json
import math
import re
from pathlib import Path
from statistics import median

import evidence as ev
import final_summary
import greedy_check
import holdout
import paired
import summarize
import trace_check

ROOT = ev.OUT.parent
CANDIDATES = paired.INTERNAL[1:]
SOURCES = {
    "response_time.py",
    "response_check.py",
    "accuracy.py",
    "quality.py",
    "record.py",
    "study.py",
    "paired.py",
    "accelerated.py",
    "accelerated_summary.py",
    "benchmark_model.py",
    "greedy_check.py",
    "public_original.py",
    "experiment.py",
    "holdout.py",
    "evidence.py",
    "trace_check.py",
    "summarize.py",
    "final_summary.py",
}


def match(times, expected):
    ev.check(len(times) == len(expected), "Unpaired clocks")
    for row, label in zip(times, expected, strict=True):
        ev.check(
            all(row[k] == label[k] for k in ("ids_sha256", "output_sha256", "eos"))
            and row["output_tokens"] == label["length"],
            "Different answer or terminal token",
        )
        t0, finish, end = (row[k] for k in ("first_ns", "last_ns", "total_ns"))
        ev.check(
            type(row["output_tokens"]) is int
            and type(row["eos"]) is bool
            and all(type(v) is int for v in (t0, finish, end))
            and 0 < t0 <= finish <= end
            and ((row["output_tokens"] == 1) == (t0 == finish)),
            "Invalid elapsed time",
        )


def audit(d, labels, control, git):
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Modified calling record",
    )
    trace_check.environment(d, control)
    name = d["profile"]
    native = name == "reference"
    screened = name == "lossless-plus"
    ev.check(
        name in paired.INTERNAL
        and name == labels["profile"] == control["profile"]
        and d["draft"] == (None if native else "mtp2")
        and d["screen_head"] is screened
        and d["control"] == labels["verified"]
        and d["traces"] == ev.fingerprint(control["traces"])
        and d["input_ids"] == holdout.INPUT_SHA
        and len(d["requests"]) == 450
        and labels["engine"] == ("native" if native else "mtp2"),
        "Mismatched model or workload",
    )
    ev.check(set(d["sources"]) == SOURCES, "Missing driver")
    rev = d["measured_at"]
    ev.check(re.fullmatch("[0-9a-f]{40}", rev), "Bad revision")
    for f, h in d["sources"].items():
        ev.sha(h)
        if git:
            ev.check(
                summarize.historical(rev, summarize.SOURCES.get(f, ev.HERE) / f) == h,
                "Modified measurement source " + f,
            )
    if native:
        ev.check(d["build"] == {}, "Unexpected native patch")
    else:
        ev.check(
            set(d["build"])
            == {p.name for p in (ev.HERE, summarize.ATTN, summarize.RMS)},
            "Build set",
        )
        for build in d["build"].values():
            for k in ("kernel", "kernel-builder"):
                ev.check(
                    build[k]["dirty"] is False
                    and re.fullmatch("[0-9a-f]{40}", build[k]["commit"]),
                    "Dirty build",
                )
    match(d["requests"], labels["results"])
    return greedy_check.coverage(d["requests"], 0 if native else 2, screened)


def metric(ref, times):
    ev.check(
        len(ref) > 0
        and len(ref) == len(times)
        and all(ev.finite(t) and t > 0 for t in times),
        "Wrong or missing timings",
    )
    n = len(ref)
    good = sum(row["correct"] for row in ref)
    outputs = sum(row["length"] for row in ref)
    total = sum(times) / 1000
    return {
        "questions": n,
        "correct": good,
        "tokens": outputs,
        "wall_seconds": total,
        "ms_p50": median(times),
        "ms_p95": sorted(times)[math.ceil(0.95 * n) - 1],
        "wall_tok_s": outputs / total,
        "correct_per_minute": good * 60 / total,
        "seconds_per_correct": total / good if good else None,
        "tokens_per_correct": outputs / good if good else None,
    }


def report(records, run_folder, sources, git, all_local):
    rows = []
    proof = {}
    for key in paired.ALL:
        if key not in records:
            continue
        reference = records[key]
        labels = reference["results"]
        if key in paired.INTERNAL:
            path = run_folder / (key + ".json")
            if not path.is_file():
                ev.check(key == "reference" or not all_local, "Missing " + key)
                continue
            launch = ev.read(path)
            ev.check(launch["profile"] == key, "Mislabeled speed record")
            details = audit(launch, reference, ev.read(sources / path.name), git)
            proof[key] = {
                "labels": reference["verified"],
                "timing": launch["verified"],
                "verification": details,
            }
            durations = [item["total_ns"] / 1e6 for item in launch["requests"]]
            boundary = "transformers" if key == "reference" else "krew"
        else:
            proof[key] = {"labels_and_timing": reference["verified"]}
            durations = [item["total_ms"] for item in labels]
            boundary = "llama.cpp-http" if key.startswith("gguf") else "native-engine"
        for task in holdout.LIMITS:
            sel = [j for j, r in enumerate(labels) if r["task"] == task]
            x = metric([labels[j] for j in sel], [durations[j] for j in sel])
            rows.append({"profile": key, "interface": boundary, "task": task, **x})
        combo = final_summary.bilingual(labels)
        index = {
            (r["row"], r["task"]): (r["length"], ms)
            for r, ms in zip(labels, durations, strict=True)
            if r["task"] != "kmmlu"
        }
        joined = []
        sums = []
        for number, pair in zip(sorted({n for n, _ in index}), combo, strict=True):
            values = [index[(number, t)] for t in ("ko", "en")]
            joined.append(
                {
                    "length": sum(length for length, _ in values),
                    "correct": pair["correct"],
                }
            )
            sums.append(sum(ms for _, ms in values))
        ev.check(len(combo) == 100 and len(index) == 200, "Incomplete bilingual panel")
        rows.append(
            {
                "profile": key,
                "interface": boundary,
                "task": "both",
                **metric(joined, sums),
            }
        )
    ev.check(rows, "No timed records")
    return {"inputs": holdout.INPUT_SHA, "proof": proof, "results": rows}


def export(data, folder, write):
    stream = io.StringIO()
    writer = csv.DictWriter(
        stream, fieldnames=list(data["results"][0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(data["results"])
    outputs = {
        "summary.csv": stream.getvalue(),
        "summary.json": json.dumps(data, indent=2, allow_nan=False) + "\n",
    }
    for name, body in outputs.items():
        dest = folder / name
        if write:
            dest.write_text(body)
        ev.check(dest.read_bytes() == body.encode(), "Stale " + name)
    print("Verified", len(data["proof"]), "timing paths")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=ROOT / "response")
    p.add_argument("--evidence", type=Path, default=ROOT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--complete", action="store_true")
    a = p.parse_args()
    data = paired.load(a.evidence, git=a.git)
    value = report(data, a.folder, a.evidence / "lowbit", a.git, a.complete)
    export(value, a.folder, a.write)
