"""Recompute the community-input comparison without a GPU or external runner."""

import argparse
import csv
import io
import json
import re
import statistics
from pathlib import Path

import accelerated_summary as history
import evidence as ev
import input_grid
import public_suite
import summarize
import trace_check
from grid_fixture import fixture, valid

OUT = ev.OUT.parent / "community-inputs"
GROUPS = {"text": slice(0, 14), "tools": slice(14, 16), "jsonl": slice(16, 17)}
METHODS = {
    "reference": 0,
    "plain": 0,
    "mtp2": 2,
    "dfauto": 7,
    "screen-plain": 0,
    "screen-mtp2": 2,
    "screen-dfauto": 7,
}
SOURCES = {
    "record.py",
    "benchmark_model.py",
    "quality.py",
    "accuracy.py",
    "public_suite.py",
    "public_local.py",
    "public_original.py",
    "accelerated.py",
    "accelerated_summary.py",
    "grid_fixture.py",
    "grid_run.py",
    "grid_check.py",
    "input_grid.py",
    "trace_check.py",
    "study.py",
    "experiment.py",
    "summarize.py",
    "evidence.py",
}
DRAFT = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
CTRL = "reference"
MATCHES = ("output_tokens", "output_sha256", "stop", "fixture")


def fingerprint(d):
    return ev.fingerprint({k: v for k, v in d.items() if k != "verified"})


def inspect_grid(d, original, control, git=False):
    method = d["method"]
    ev.check(method in METHODS, "Unknown method")
    native = method == CTRL
    ev.check(d["verified"] == fingerprint(d), "Changed input grid record")
    trace_check.environment(d, control)
    ev.check(
        d["profile"]
        == control["profile"]
        == ("reference" if native else "lossless-plus"),
        "Weight set",
    )
    ev.check(d["traces_sha256"] == ev.fingerprint(control["traces"]), "Trace mismatch")
    ev.check(d["thinking"] is False and d["sources"].keys() == SOURCES, "Configuration")
    ev.check(d["input_sha256"] == input_grid.EXPECTED, "Unknown prompt set")
    ev.check(
        d["draft"] == (DRAFT if method.endswith("dfauto") else None), "Draft mismatch"
    )
    commit = d["measured_at"]
    ev.check(re.fullmatch(r"[a-f0-9]{40}", commit), "Measurement revision")
    for name, value in d["sources"].items():
        ev.sha(value)
        if git:
            p = summarize.SOURCES.get(name, ev.HERE) / name
            ev.check(
                value == summarize.historical(commit, p), f"Source drift at {name}"
            )
    if native:
        ev.check(d == original and "build" not in d, "Stock must be unpatched")
    else:
        ev.check(
            d["reference_sha256"] == original["verified"]
            and original["method"] == CTRL,
            "Control mismatch",
        )
        ev.check(
            d["sources"] == original["sources"] and d["prompts"] == original["prompts"],
            "Changed measurement procedure",
        )
        builds = d["build"]
        ev.check(
            builds.keys() == {ev.HERE.name, summarize.ATTN.name, summarize.RMS.name},
            "Missing build",
        )
        for b in builds.values():
            for name in ("kernel", "kernel-builder"):
                ev.check(
                    not b[name]["dirty"]
                    and re.fullmatch(r"[a-f0-9]{40}", b[name]["commit"]),
                    "Modified kernel",
                )
    prompts = input_grid.audit(d["prompts"])
    count = 1 if native else 3
    ev.check(
        len(d["runs"]) == count and d["peak_bytes"] > 0, "Missing trials or memory"
    )
    for trial, rows in enumerate(d["runs"]):
        ev.check(len(rows) == 17, "Incomplete community benchmark")
        for p, x, y in zip(prompts, rows, original["runs"][0], strict=True):
            ev.check(x["name"] == p["name"] and x["repeat"] == trial, "Prompt order")
            ev.check(
                x["capacity"] == (16384 if p["category"] == "SATURATION" else 4096),
                "Unexpected cache size",
            )
            ev.check(
                all(x.get(k) == y.get(k) for k in MATCHES),
                "Different tokens, stop or fixture",
            )
            n = x["output_tokens"]
            ev.sha(x["output_sha256"])
            ev.check(
                type(n) is int
                and (2 <= n <= p["max_tokens"])
                and (
                    x["stop"] == "stop"
                    or (x["stop"] == "length" and n == p["max_tokens"])
                ),
                "Stop or length",
            )
            ev.check(
                ("fixture" in x) == (p["category"] == "SATURATION"), "Fixture check"
            )
            if "fixture" in x:
                ev.check(valid(x["fixture"]), "Invalid JSONL counts")
            first, decode, total = [x[k] for k in ("first_ns", "decode_ns", "total_ns")]
            ev.check(
                all(type(v) is int and v > 0 for v in (first, decode, total))
                and first + decode <= total,
                "Clock mismatch",
            )
        history.proposals(rows, METHODS[method], adaptive=method.endswith("dfauto"))


def regrade(d, private, tok):

    ids = ev.read(private / (d["method"] + ".json"))
    for sampled, run in zip(ids, d["runs"], strict=True):
        for output, row in zip(sampled, run, strict=True):
            ev.tokens(output, row["output_tokens"])
            ev.check(
                public_suite.ids_sha(output) == row["output_sha256"], "Output drift"
            )
            ev.check(
                not set(output[:-1]).intersection(ev.EOS)
                and (output[-1] in ev.EOS) == (row["stop"] == "stop"),
                "Inconsistent EOS",
            )
            if "fixture" in row:
                ev.check(
                    fixture(tok.decode(output, skip_special_tokens=True))
                    == row["fixture"],
                    "JSONL regrade",
                )


def summary(d):
    method = d["method"]
    for group, section in GROUPS.items():
        samples = [x for run in d["runs"] for x in run[section]]
        ticks = sum(x["decode_ns"] for x in samples)
        total = sum(x["total_ns"] for x in samples)
        steps = sum(x["output_tokens"] - 1 for x in samples)
        stat = history.proposals(
            samples, METHODS[method], adaptive=method.endswith("dfauto")
        )
        yield {
            "method": method,
            "group": group,
            "per_run": len(samples) // len(d["runs"]),
            "repeats": len(d["runs"]),
            "tokens_per_run": (steps + len(samples)) // len(d["runs"]),
            "mean_tok_s": statistics.mean(
                (x["output_tokens"] - 1) * 1e9 / x["decode_ns"] for x in samples
            ),
            "weighted_tok_s": steps * 1e9 / ticks,
            "end_to_end": (steps + len(samples)) * 1e9 / total,
            "median_first_ms": statistics.median(x["first_ns"] for x in samples) / 1e6,
            "wall_s_per_run": total / len(d["runs"]) / 1e9,
            "mean_committed": stat["mean_committed"],
        }


def collect(folder, records, git, recheck=None):
    original = ev.read(folder / "reference.json")
    base = ev.read(records / "reference.json")
    results = []
    for method in METHODS:
        path = folder / (method + ".json")
        if not path.exists():
            continue
        d = ev.read(path)
        ev.check(d["method"] == method, "Method mismatch")
        previous = ev.read(
            records / ("reference.json" if method == CTRL else "lossless-plus.json")
        )
        ev.validate(previous, base)
        inspect_grid(d, original, previous, git)
        if recheck:
            regrade(d, *recheck)
        results.extend(summary(d))
    return results


def table(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=OUT)
    parser.add_argument("--records", type=Path, default=ev.OUT)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--git", action="store_true")
    parser.add_argument(
        "--regrade", type=Path, nargs=2, metavar=("CHECKPOINT", "PRIVATE_IDS")
    )
    a = parser.parse_args()
    recheck = None
    if a.regrade:
        from transformers import AutoTokenizer

        root, priv = a.regrade
        recheck = (
            priv,
            AutoTokenizer.from_pretrained(
                root / "tokenizer-compat", local_files_only=True
            ),
        )
    rows = collect(a.folder, a.records, a.git, recheck)
    files = {
        "summary.json": json.dumps(rows, indent=2, allow_nan=False) + "\n",
        "summary.csv": table(rows),
    }
    for k, v in files.items():
        f = a.folder / k
        if a.write:
            f.write_text(v)
        ev.check(f.read_text() == v, "Stale table")
    print(files["summary.csv"], end="")
