"""Run a mixed-dtype tuple through a real offline kernels benchmark process."""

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
SCRIPT = """import torch
from kernels.benchmark import Benchmark


class StateProbe(Benchmark):
    bitwise_verification = True

    def setup(self):
        self.x = torch.arange(8,device=self.device,dtype=torch.bfloat16)
        self.params = {"case": "@CASE@"}

    def benchmark_scan(self):
        y = self.kernel.apply(self.x)
        state = torch.zeros(4,3,device=self.device).t()
        if "@CASE@" in ("wrong", "hidden", "alias"):
            state[-1,-1] = 1
        elif "@CASE@" == "sign":
            state[-1,-1] = -0.
        self.state = state
        self.out = y if "@CASE@" == "hidden" else (y,state)

    def verify_scan(self):
        y = self.x*self.x
        if "@CASE@" == "hidden":
            return y
        if "@CASE@" == "alias":
            return (y,self.state.zero_())
        if "@CASE@" == "missing":
            return (y,)
        return (y,torch.zeros(3,4,device=self.device))
"""


def run(folder, case, want):
    repo = folder / "verify-names"
    output = folder / (case + ".jsonl")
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
    script = SCRIPT.replace("@CASE@", case)
    (repo / "benchmarks" / "benchmark.py").write_text(script)
    child = subprocess.run(
        [
            "kernels",
            "benchmark",
            str(repo),
            "--iterations",
            "2",
            "--warmup",
            "1",
            "--json",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if want != "pass":
        absent = not output.exists() and not child.stdout.strip()
        marker = "tuple" if want == "unsupported" else "Verification failed for scan"
        if child.returncode != 1 or marker not in child.stderr or not absent:
            raise ValueError(f"Unexpected handling of {case} ({want}). {child.stderr}")
        return want
    if child.returncode:
        raise RuntimeError(child.stderr)
    rows = [json.loads(t) for t in output.read_text().splitlines()]
    if rows != [json.loads(t) for t in child.stdout.splitlines()] or len(rows) != 1:
        raise ValueError("Expected one identical record on stdout and disk")
    row = rows[0]
    if (
        row["verified"] is not True
        or row["timing_mode"] != "eager"
        or row["workload"] != "scan"
        or row["params"] != {"case": case}
        or len(row["wall_samples_ms"]) != 2
        or len(row["ref_wall_samples_ms"]) != 2
        or row["benchmark_sha"] != hashlib.sha256(script.encode()).hexdigest()
    ):
        raise ValueError("Unexpected reference or timing record")
    return want


def probe(runner):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        repo = folder / "verify-names"
        shutil.copytree(MODEL, repo / "torch-universal")
        (repo / "benchmarks").mkdir()
        cases = {
            "hidden": "pass",
            "good": "unsupported" if runner == "stock" else "pass",
        }
        if runner != "stock":
            cases.update(
                wrong="fail",
                missing="fail",
                alias="fail",
                sign="fail" if runner == "exact" else "pass",
            )
        return {case: run(folder, case, want) for case, want in cases.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runner", choices=["stock", "plain", "exact"])
    print(json.dumps(probe(p.parse_args().runner), sort_keys=True))
