"""Audit cold-prompt GSQ-RCO measurements and paired grading using the standard library."""

import argparse
import csv
import io
import json
import re
from pathlib import Path

import answer_time
import community_summary as cs
import evidence as ev
import external_summary as external
import matchup
import summarize

OUT = ev.OUT.parent / "gsq"
MANIFEST_PATH = ev.HERE / "fixtures/gsq.json"
MANIFEST = ev.read(MANIFEST_PATH)
MANIFEST_SHA = "e7349c86691c14ebc8e71554a780f13385770b935c966ce71f3c18add74c0912"
TABLE = "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
MODES = {"iq2-s": "IQ2_S", "iq3-xxs": "IQ3_XXS", "q3-k": "Q3_K", "iq2-s-plain": "IQ2_S"}


def inputs(name):
    ev.check(name in MODES, "Unknown GSQ-RCO build")
    return f"Qwen4-35B-A3B-GSQ-RCO-{MODES[name]}-00001-of-00002.gguf", TABLE


def options(name):
    file, table = inputs(name)
    base = [
        "llama-server",
        "-m",
        file,
        "--ple",
        Path(table).name,
        *[
            "-ngl",
            "999",
            "-fa",
            "on",
            "-np",
            "1",
            "-c",
            "8192",
            "-b",
            "2048",
            "-ub",
            "2048",
            "-cram",
            "0",
            "-t",
            "6",
            "-tb",
            "10",
            "-fit",
            "off",
            "--alias",
            "krew-qwen4",
            "--no-ui",
            "--no-mmproj",
            "-lzm",
            "off",
        ],
    ]
    if not name.endswith("-plain"):
        # These models include an MTP layer. Do not mix in a separate draft file.
        base.extend(
            [
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "3",
                "--spec-draft-ngl",
                "999",
                "--spec-draft-p-min",
                "0.3",
            ]
        )
    return base


def programs():
    return {
        **{
            name: ev.HERE / name
            for name in (
                "gsq_check.py",
                "gsq_run.py",
                "community.py",
                "public_suite.py",
                "external_eval.py",
                "external_summary.py",
                "grading.py",
                "engines.py",
                "holdout.py",
                "evidence.py",
            )
        },
        **{
            name: ev.HERE.parent / "gb10-rmsnorm-gated" / name
            for name in ("quality.py", "benchmark_model.py")
        },
    }


def settings(setup, name, git):
    ev.check(
        setup["files"] == list(inputs(name))
        and setup["manifest_sha256"] == cs.sha(MANIFEST_PATH) == MANIFEST_SHA
        and setup["flags"] == options(name)
        and setup["device"] == "NVIDIA GB10, 580.196.07"
        and setup["llama_cpp"] == cs.CPP
        and any(cs.CPP[:7] in line for line in setup["server_version"]),
        "Different weights, device or llama.cpp configuration",
    )
    ev.sha(setup["server_sha256"])
    rev = setup["commit"]
    ev.check(re.fullmatch("[a-f0-9]{40}", rev), "Unknown experiment revision")
    paths = programs()
    ev.check(setup["programs"].keys() == paths.keys(), "Missing harness files")
    for key, path in paths.items():
        sha = setup["programs"][key]
        ev.sha(sha)
        if git:
            ev.check(summarize.historical(rev, path) == sha, "Changed source " + key)


def integrity(row):
    ev.check(
        row["verified"]
        == ev.fingerprint({k: v for k, v in row.items() if k != "verified"}),
        "Changed observation",
    )


def controls(panel, git):
    raw = ev.read(panel / "lowbit" / "reference.json")
    public = ev.read(panel / "public-reference.json")
    integrity(public)
    ev.check(
        public["traces_sha256"] == ev.fingerprint(raw["traces"]),
        "Unlinked public control",
    )
    original = ev.read(panel / "holdout" / "reference.json")
    external.fs.audit(original, original, raw, git=git)
    q4 = ev.read(panel / "community" / "gguf-head.json")
    answers = ev.read(panel / "external" / "gguf-head.json")
    external.audit(answers, "gguf-head", q4, original)
    return raw["traces"], public["public"], original["results"], q4, answers


def scores(run, reference, setup, name, q4):
    integrity(run)
    ev.check(
        run["engine"] == name
        and run["setup"] == setup
        and run["input_ids"] == external.holdout.INPUT_SHA
        and run["workload"] == q4["workload"]
        and run["drivers"] == q4["drivers"] == external.drivers()
        and all(setup["programs"][k] == v for k, v in run["drivers"].items()),
        "Changed 450-answer workload or drivers",
    )
    return external.compare(run["results"], reference)


def audit(data, name, traces, public, reference, q4, answers, *, git):
    integrity(data)
    setup = data["setup"]
    settings(setup, name, git)
    ev.check(
        setup["server_sha256"] == q4["provenance"]["server_sha256"]
        and setup["server_version"] == q4["provenance"]["server_version"],
        "Different llama.cpp executable",
    )
    cases = cs.fixed(data["cases"], traces, server=True)
    for row in cases.values():
        ev.check(
            (row["proposed"] > 0) == (not name.endswith("-plain")),
            "MTP not used as requested",
        )
    for case in data["cases"].values():
        for sample in case["samples"]:
            ev.check(
                (sample["timings"].get("draft_n", 0) > 0)
                == (not name.endswith("-plain")),
                "MTP mode changed",
            )
    panel = matchup.compare_rows(public, data["public"])
    ev.check(
        panel["same_ids"] is None
        and all(
            r.get("cache_n") in (None, 0) and "text_sha256" in r
            for r in data["public"]["samples"]
        ),
        "Expected streamed output text and no cache hit",
    )
    graded = scores(data["graded"], reference, setup, name, answers)
    file, table = inputs(name)
    return {
        "fixed": cases,
        "public": panel,
        "versus_q4_public": matchup.paired(data["public"], q4["public"]),
        "answers": graded,
        "file_bytes": MANIFEST["files"][file]["bytes"],
        "table_bytes": MANIFEST["files"][table]["bytes"],
    }


def outcomes(a, b):
    ev.check(len(a) == len(b) == 450, "Incomplete draft comparison")
    for x, y in zip(a, b, strict=True):
        external.row_valid(x, y)
        external.row_valid(y, x)
    same = sum(
        x["output_sha256"] == y["output_sha256"] for x, y in zip(a, b, strict=True)
    )
    return {"identical": same, "grade": ev.transitions(a, b)}


def report(folder, panel, git, write):
    use = controls(panel, git)
    _, _, reference, _, q4 = use
    result = {}
    series = {"reference": q4["results"]}
    for key in MODES:
        data = ev.read(folder / (key + ".json"))
        result[key] = audit(data, key, *use, git=git)
        series[key] = data["graded"]["results"]
    pairs = {k: (v, [r["total_ms"] for r in v]) for k, v in series.items()}
    rows = []
    for key, (answers, ms) in pairs.items():
        for task in answer_time.TASKS:
            row = answer_time.measure(reference, answers, ms, task)
            rows.append(
                {
                    "profile": "q4-mtp" if key == "reference" else key,
                    "task": task,
                    **row,
                }
            )
    results = {
        "measurements": result,
        "iq2_mtp_effect": outcomes(series["iq2-s-plain"], series["iq2-s"]),
        "correct_per_second_over_q4_mtp": answer_time.gains(pairs),
    }
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for path, body in (
        (folder / "answers.csv", stream.getvalue()),
        (
            folder / "summary.json",
            json.dumps(results, indent=2, allow_nan=False) + "\n",
        ),
    ):
        if write:
            path.write_text(body)
        ev.check(path.read_bytes() == body.encode(), "Stale GSQ comparison")
    print("Verified 4 llama.cpp runs, 96 public requests and 1,800 graded outputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--panel", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    report(a.folder, a.panel, a.git, a.write)
