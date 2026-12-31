"""Run both workload names with and without the error in row eight."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "verify-names" / "torch-universal"
CASES = ("clean", "broken", "control", "control-broken")


def source(case):
    text = (HERE / "benchmark.py").read_text()
    if case.startswith("control"):
        text = text.replace("_benchmark_decode", "_wide_decode")
    if "broken" not in case:
        text = text.replace("        self.out[7:] += 1\n", "")
    return text.encode()


def expected(case, fixed):
    control = case.startswith("control")
    name = "wide_decode" if control else "benchmark_decode"
    bad = "broken" in case and (control or fixed)
    sizes = (
        [8] if fixed and case == "broken" else [1, 8] if fixed or control else [1, 1]
    )
    tags = ["Probe.decode"]
    if control or fixed:
        tags.append("Probe." + name)
    return {
        "script": hashlib.sha256(source(case)).hexdigest(),
        "rows": sizes,
        "status": 1 if bad else 0,
        "verified": [] if bad else sorted(tags),
        "failed": [name] if bad else [],
    }


def capture(script, code, stdout, stderr):
    setups = sorted(
        int(s[len("Probe rows=") :])
        for s in stderr.splitlines()
        if s.startswith("Probe rows=")
    )
    denied = [
        s[len("Verification failed for ") :]
        for s in stderr.splitlines()
        if s.startswith("Verification failed for ")
    ]
    digest = hashlib.sha256(script).hexdigest()
    verified = []
    if '"timingResults"' in stdout:
        result = json.loads(stdout)
        if (
            result["benchmarkScriptSha"] != digest
            or result["kernelCommitSha"] != "179a4d4"
        ):
            raise ValueError("Different release fixture")
        for row in result["results"]:
            if (
                row.get("verified") is not True
                or row["timingResults"]["iterations"] != 2
            ):
                raise ValueError("Missing release verification")
            verified.append(row["workload"])
    elif stdout.strip():
        for line in stdout.splitlines():
            row = json.loads(line)
            if not (
                row["benchmark_sha"] == digest
                and row["kernel_sha"] == "179a4d4"
                and row["warmup"] == 1
                and row["iterations"] == 2
                and row["verified"] is True
                and row["params"] == {"rows": 1 if row["workload"] == "decode" else 8}
            ):
                raise ValueError("Unexpected JSON Lines record")
            verified.append(row["benchmark"] + "." + row["workload"])
    return {
        "script": digest,
        "rows": setups,
        "status": code,
        "verified": sorted(verified),
        "failed": denied,
    }


def run(case, fixed):
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES="",
    )
    for key in ("LOCAL_KERNELS", "HF_TOKEN", "HF_TOKEN_PATH", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(key, None)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "verify-names"
        shutil.copytree(MODEL, path / "torch-universal")
        (path / "benchmarks").mkdir()
        script = source(case)
        (path / "benchmarks" / "benchmark.py").write_bytes(script)
        r = subprocess.run(
            [
                "kernels",
                "benchmark",
                str(path),
                "--iterations",
                "2",
                "--warmup",
                "1",
                "--json",
            ],
            text=True,
            env=env,
            capture_output=True,
            check=False,
        )
        value = capture(script, r.returncode, r.stdout, r.stderr)
        if value != expected(case, fixed):
            raise ValueError(f"Unexpected {case} outcome {value}\n{r.stderr}")
        return value


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixed", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            {case: run(case, args.fixed) for case in CASES}, indent=2, sort_keys=True
        )
    )
