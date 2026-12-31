"""Run the same public prompts and 450 private ID sequences on GSQ-RCO GGUF.

Start a loopback llama.cpp instance per setting. Keep server logs, original evaluation
prompts and output IDs private. The score report stores hashes and grades.
"""

import argparse
import hashlib
import subprocess
from pathlib import Path

import community as c
import evidence as ev
import external_eval as run
import external_summary as external
import gsq_check as check
import public_suite


def prepare(a):
    model, table = check.inputs(a.name)
    for key in (model, table):
        local = a.snapshot / key
        expected = check.MANIFEST["files"][key]
        print("checking", key, flush=True)
        ev.check(local.stat().st_size == expected["bytes"], "Wrong GGUF size")
        with local.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        ev.check(actual == expected["sha256"], "Wrong GGUF digest")
    version = subprocess.check_output(
        [str(a.server), "--version"], stderr=subprocess.STDOUT, text=True
    )
    ev.check(c.CPP[:7] in version, "Build the pinned llama.cpp version")
    flags = check.options(a.name)
    opts = flags.copy()
    opts[0] = str(a.server)
    opts[2] = str(a.snapshot / model)
    opts[opts.index("--ple") + 1] = str(a.snapshot / table)
    ev.check(
        not subprocess.check_output(["git", "status", "--porcelain"], cwd=ev.ROOT),
        "Use a clean experiment tree",
    )
    setup = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ev.ROOT, text=True
        ).strip(),
        "files": [model, table],
        "flags": flags,
        "device": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
        "manifest_sha256": run.sha(check.MANIFEST_PATH),
        "programs": {key: run.sha(path) for key, path in check.programs().items()},
        "server_sha256": run.sha(a.server),
        "server_version": [
            s for s in version.splitlines() if s.startswith(("version:", "built with "))
        ],
        "llama_cpp": c.CPP,
    }
    check.settings(setup, a.name, True)
    return opts, setup


def measure(a):
    a.private.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    output = a.out / (a.name + ".json")
    ev.check(not output.exists(), "Keep previous observations")
    prompt = a.private / (a.name + "-speed.json")
    answers = a.private / (a.name + "-answers.json")
    inputs = run.prepare(a.root)
    if not a.regrade:
        opts, setup = prepare(a)
        tok = c.AutoTokenizer.from_pretrained(
            a.root / "tokenizer-compat", local_files_only=True
        )
        with c.server(opts, a.private / (a.name + ".log")) as client:
            if not prompt.exists():
                data = {
                    "setup": setup,
                    "cases": c.run(
                        argparse.Namespace(tokens=128, repeats=3), tok, client
                    ),
                }
                data["public"] = public_suite.run_suite(
                    client.call, "krew-qwen4", a.questions, 2
                )
                run.save(prompt, data)
            else:
                ev.check(ev.read(prompt)["setup"] == setup, "Changed server settings")
            run.generate(
                inputs,
                answers,
                a.name,
                setup,
                lambda ids, n: client.generate(ids, n, fixed=False),
            )
    data = ev.read(prompt)
    data["graded"] = external.grade(a.root, answers)
    data["verified"] = ev.fingerprint(data)
    check.audit(data, a.name, *check.controls(a.panel, True), git=True)
    run.save(output, data)
    print("verified", a.name, data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=check.MODES)
    for key in ("root", "snapshot", "server", "questions", "private", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--panel", type=Path, default=check.OUT.parent)
    p.add_argument("--regrade", action="store_true")
    measure(p.parse_args())
