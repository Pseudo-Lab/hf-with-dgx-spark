"""Regrade fixed responses in a disposable CPU-only container, never on the host."""

import argparse
import base64
import csv
import json
import re
import subprocess
from pathlib import Path

import humaneval_check as check

ev = check.ev


def grade(data, solutions, image, *, control=False):
    ev.check(
        re.fullmatch("sha256:[0-9a-f]{64}", image) is not None,
        "Build the evaluator and pass its image ID",
    )
    ev.check(
        set(solutions) == set(check.TASKS)
        and all(
            isinstance(s, str) and len(s.encode()) < 100000 for s in solutions.values()
        ),
        "Missing or excessive solutions",
    )
    payload = {
        "test": base64.b64encode(check.source(data, check.DATA)).decode(),
        "solutions": solutions,
        "control": control,
    }
    script = (ev.HERE / "humaneval_box.py").read_text()
    # No workspace, credentials, GPU device or writable host path is shared.
    p = subprocess.run(
        [
            "docker",
            "run",
            "-i",
            "--rm",
            "--pull",
            "never",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            "65534:65534",
            "--pids-limit",
            "96",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=128m",
            "--memory=4g",
            "--memory-swap=4g",
            "--cpus=2",
            "--ulimit",
            "core=0:0",
            "--ulimit",
            "nofile=256:256",
            "--entrypoint",
            "python",
            image,
            "-I",
            "-B",
            "-c",
            script,
        ],
        input=json.dumps(payload, allow_nan=False).encode(),
        stdout=subprocess.PIPE,
        check=True,
    )
    result = json.loads(p.stdout)
    check.verify(result, control=control)
    for row in result["examples"]:
        ev.check(
            row["raw"] == check.sha(solutions[row["task"]].encode()), "Different answer"
        )
    return result


def identity(image):
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ev.HERE, text=True
    ).strip()
    meta = {
        "revision": rev,
        "sources": {
            k: check.sha((ev.HERE / k).read_bytes()) for k in sorted(check.SCRIPTS)
        },
        "image": image.removeprefix("sha256:"),
    }
    check.check_scripts(meta, True)
    return meta


def swift(data, image):
    def collect(kind):
        rows = list(
            map(
                json.loads,
                check.source(data, "swift_humaneval_" + kind + ".jsonl").splitlines(),
            )
        )
        ev.check(len(rows) == len(check.TASKS), "Missing answers")
        return {r["task_id"]: r["solution"] for r in rows}

    meta = identity(image)
    answers = collect("raw")
    sanitized = collect("samples")
    previous = json.loads(check.source(data, "swift_humaneval_eval_results.json"))
    ev.check(
        previous["hash"] == "fe585eb4df8c88d844eeb463ea4d0302"
        and set(previous["eval"]) == set(check.TASKS),
        "Wrong problem set",
    )
    check.source(data, "README.md")
    speed = {}
    for k in ("ctx", "promessi"):
        rows = csv.DictReader(
            check.source(data, "swift_" + k + ".csv").decode().splitlines()
        )
        speed[k] = [
            [
                int(r["ctx_tokens"]),
                float(r["prefill_tps"]),
                float(r["gen_tps"]),
                float(r["accept_pct"]),
            ]
            for r in rows
        ]
    result = grade(data, answers, image, control=True)
    for row in result["examples"]:
        key = row["task"]
        (ref,) = previous["eval"][key]
        ev.check(
            row["solution"] == check.sha(sanitized[key].encode())
            and sanitized[key] == ref["solution"]
            and key == ref["task_id"]
            and row["status"] == [ref["base_status"], ref["plus_status"]],
            "Changed code or disagreement on " + key,
        )
    d = {
        "commit": check.SWIFT,
        "oracle": check.ORACLE,
        "files": check.SOURCE,
        "speed": speed,
        "result": result,
        "grader": meta,
    }
    d["verified"] = ev.fingerprint(d)
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("image", type=Path, help="Docker build --iidfile output")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    item = swift(a.data, a.image.read_text().strip())
    print(check.swift(item, True))
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open("x") as out:
        json.dump(item, out, allow_nan=False, indent=2)
        out.write("\n")
