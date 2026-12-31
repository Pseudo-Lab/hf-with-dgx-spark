"""Run the real kernels executable and check all three output-buffer cases."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASES = ("shared", "independent", "correct")


def check(name, fixed, status, output, log):
    fail = name == "independent" or (fixed and name == "shared")
    if fail:
        if (
            status != 1
            or output.strip()
            or "Verification failed for rows" not in log.splitlines()
        ):
            raise RuntimeError(
                f"Expected a verification failure for {name}, got status {status}\n{log}"
            )
        return "rejected"
    if status:
        raise RuntimeError(f"Unexpected CLI failure for {name}\n{log}")
    doc = json.loads(output)
    # 0.19.1 writes a single report. Newer development builds use JSON Lines.
    if "results" in doc:
        (row,) = doc["results"]
        key = row["workload"]
        kernel = doc["kernelCommitSha"]
        benchmark = doc["benchmarkScriptSha"]
        count = row["timingResults"]["iterations"]
    else:
        row = doc
        key = row["benchmark"] + "." + row["workload"]
        kernel = row["kernel_sha"]
        benchmark = row["benchmark_sha"]
        count = row["iterations"]
    source = ROOT / "benchmarks/benchmark.py"
    writer = ROOT / "torch-universal/__init__.py"
    if not (
        key == "Rows.rows"
        and row["verified"] is True
        and count == 2
        and kernel == hashlib.sha256(writer.read_bytes()).hexdigest()[:7]
        and benchmark == hashlib.sha256(source.read_bytes()).hexdigest()
    ):
        raise RuntimeError("Unexpected benchmark, source or decision")
    return "false pass" if name == "shared" else "verified"


def run(fixed):
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for key in ("LOCAL_KERNELS", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH"):
        env.pop(key, None)
    for case in CASES:
        result = subprocess.run(
            [
                "kernels",
                "benchmark",
                str(ROOT),
                "--iterations",
                "2",
                "--warmup",
                "1",
                "--json",
            ],
            env={**env, "DEMO_CASE": case},
            capture_output=True,
            text=True,
            check=False,
        )
        decision = check(case, fixed, result.returncode, result.stdout, result.stderr)
        print(case, decision, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--fixed", action="store_true", help="Require both wrong outputs to fail."
    )
    run(p.parse_args().fixed)
