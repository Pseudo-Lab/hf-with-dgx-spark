"""Check 164 HumanEval+ grades against frozen public files and test counts."""

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

import evidence as ev
import summarize

OUT = ev.OUT.parent / "humaneval"
SWIFT = "c299d86c8e1a1ab66c9732c990ac2265c01f3455"
ORACLE = "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e"
SOURCE = {
    "HumanEvalPlus.jsonl.gz": "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101",
    "swift_humaneval_eval_results.json": "59d7858792b3808b016c5218f5fc40e12aa57dcf5fa6341414ed5b0d72c0602a",
    "swift_humaneval_raw.jsonl": "37291bde60f5dd15e477f4820adda404cad43e8d2131b1ccde946d1a362e550a",
    "swift_humaneval_samples.jsonl": "c3e258772d703434960bc55765a661f4be11b7400de282ccc3731ca49a506732",
    "swift_ctx.csv": "85069e7a63339ff76c23f2b4c334451d11517b267957268101bf73b7212e8a35",
    "swift_promessi.csv": "223e815241bb3650bd7139304942281a5d457a2586b24ce0711cb3b3daf1373d",
    "README.md": "6f7583bc476207a531fe4032d585d7cecc3d404540bd9191b37cc22f8d6dd9c3",
}
SCRIPTS = {
    "humaneval_box.py",
    "humaneval_check.py",
    "humaneval_grade.py",
    "evalplus/Dockerfile",
}
DATA = "HumanEvalPlus.jsonl.gz"
TASKS = tuple(f"HumanEval/{i}" for i in range(164))
LABELS = "5de2b042a7ea26b9a7600ac020be732238bae7d7ec59c00f086d860a927172b0"
TESTS = "ca5c6d42fabda47dbe37dc5c4b4932c93c7ca77826ef6c2d10b5ff823a92530c"
VERSIONS = {
    "evalplus": "0.3.1",
    "numpy": "1.26.4",
    "psutil": "6.1.1",
    "tree-sitter": "0.23.2",
    "tree-sitter-python": "0.23.6",
}
PROMPT = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
PEER = OUT / "swift.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source(root, name):
    b = (root / name).read_bytes()
    ev.check(sha(b) == SOURCE[name], "Unexpected source " + name)
    return b


def tasks(root):
    data = list(map(json.loads, gzip.decompress(source(root, DATA)).splitlines()))
    ev.check(tuple(p["task_id"] for p in data) == TASKS, "Reordered tasks")
    return data


def chat(p):
    return PROMPT + "\n```python\n" + p["prompt"].strip() + "\n```"


def check_scripts(meta, git):
    rev = meta["revision"]
    ev.check(
        isinstance(rev, str)
        and re.fullmatch("[0-9a-f]{40}", rev)
        and set(meta["sources"]) == SCRIPTS,
        "Wrong grading code",
    )
    for k, v in meta["sources"].items():
        ev.sha(v)
        if git:
            ev.check(
                summarize.historical(rev, ev.HERE / k) == v, "Grading code mismatch"
            )
    ev.sha(meta["image"])


def verify(result, *, control):
    ev.check(
        result["judge"]
        == "905bef8d559bfd955780b670c93a76f5b7a4a09b2a521170ff67de15d389ff96"
        and result["versions"] == VERSIONS
        and result["control"] is control
        and result["python"].startswith("3.11."),
        "Unexpected scoring environment",
    )
    rows = result["examples"]
    ev.check(
        tuple(r["task"] for r in rows) == TASKS
        and ev.fingerprint([(r["task"], r["tests"]) for r in rows]) == TESTS,
        "Missing tasks or test cases",
    )
    for row in rows:
        ev.sha(row["raw"])
        ev.sha(row["solution"])
        ev.check(
            type(row["empty"]) is bool
            and len(row["status"]) == 2
            and set(row["status"]) <= {"pass", "fail", "timeout"},
            "Invalid grading result",
        )
    flags = [(x["status"][0] == "pass", x["status"][1] == "pass") for x in rows]
    return {
        "base": sum(b for b, _ in flags),
        "plus": sum(b and p for b, p in flags),
        "missed_base_only": sum((not b) and p for b, p in flags),
        "lost_to_plus": sum(b and not p for b, p in flags),
        "empty": sum(x["empty"] for x in rows),
        "timeouts": sum("timeout" in x["status"] for x in rows),
        "tests": [sum(x["tests"][j] for x in rows) for j in (0, 1)],
    }


def swift(record, git):
    ev.check(
        record["verified"]
        == ev.fingerprint({k: v for k, v in record.items() if k != "verified"})
        and record["commit"] == SWIFT
        and record["oracle"] == ORACLE
        and record["files"] == SOURCE,
        "Wrong reference",
    )
    check_scripts(record["grader"], git)
    run = record["result"]
    summary = verify(run, control=True)
    ev.check(
        ev.fingerprint(run["examples"]) == LABELS
        and summary["base"] == 144
        and summary["plus"] == 138,
        "Different public grades",
    )
    ev.check(
        record["speed"]
        == {
            "ctx": [
                [1875, 1961.47, 136.27, 94.55],
                [7067, 2065.23, 107.17, 79.69],
                [27781, 1988.61, 99.72, 84.87],
                [112096, 1794.15, 118.69, 89.83],
            ],
            "promessi": [
                [2073, 2114.6, 49.28, 66.07],
                [8449, 2233.64, 44.3, 47.22],
                [34831, 2060.56, 56.65, 69.62],
                [991329, 886.08, 19.53, 25],
            ],
        },
        "Wrong public context sweep",
    )
    return summary


def compare(before, after):
    out = {}
    for j, name in enumerate(("base", "plus")):

        def passed(row, j=j):
            return all(k == "pass" for k in row["status"][: j + 1])

        diff = [
            int(passed(b)) - int(passed(a)) for a, b in zip(before, after, strict=True)
        ]
        up, down = diff.count(1), diff.count(-1)
        out[name] = {
            "gained": up,
            "lost": down,
            "delta_pp": 100 * (up - down) / len(diff),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--git", action="store_true")
    p.add_argument("peer", nargs="?", type=Path, default=PEER)
    args = p.parse_args()
    print(swift(ev.read(args.peer), args.git))
