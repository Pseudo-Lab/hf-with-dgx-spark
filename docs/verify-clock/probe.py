"""Offline CLI probe for separate verification and reference timing. Uses a CPU only."""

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
SCRIPT = """import sys
import torch
from kernels.benchmark import Benchmark

class ClockProbe(Benchmark):
    def setup(self):
        self.x=torch.arange(8,device=self.device,dtype=torch.float32)
        self.params={"rows":8}

    def benchmark_checked(self):
        self.out=self.kernel.apply(self.x)

    def verify_checked(self):
        print("Probe verification",file=sys.stderr)
        return self.x*self.x

    def benchmark_missing(self):
        self.out=self.kernel.apply(self.x)
"""


def run(folder, mode):
    repo = folder / "verify-names"
    output = folder / (mode + ".jsonl")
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
    opts = []
    script = SCRIPT
    if mode != "control":
        opts.append("--no-reference-timing")
    if mode == "skip":
        opts.extend(["--baseline", str(folder / "control.jsonl")])
    if mode == "broken":
        script = script.replace("return self.x*self.x", "return self.x*self.x+1")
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
            *opts,
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    calls = child.stderr.splitlines().count("Probe verification")
    if calls != (4 if mode == "control" else 1):
        raise ValueError(f"Wrong reference count {calls} for {mode}. {child.stderr}")
    if mode == "broken":
        if (
            child.returncode != 1
            or "Verification failed for checked" not in child.stderr
            or output.exists()
        ):
            raise ValueError("Accepted bad output or wrote a misleading record")
        return {"calls": calls, "failed": "checked"}
    if child.returncode:
        raise RuntimeError(child.stderr)
    rows = [json.loads(t) for t in output.read_text().splitlines()]
    if rows != [json.loads(t) for t in child.stdout.splitlines()] or len(rows) != 2:
        raise ValueError("Expected two identical records on stdout and disk")
    indexed = {x["workload"]: x for x in rows}
    if set(indexed) != {"checked", "missing"}:
        raise ValueError("Unexpected workload set")
    for name, row in indexed.items():
        expected = True if name == "checked" else None
        if (
            row["verified"] is not expected
            or row["timing_mode"] != "eager"
            or len(row["wall_samples_ms"]) != 2
            or row["benchmark_sha"] != hashlib.sha256(script.encode()).hexdigest()
        ):
            raise ValueError("Unexpected kernel record")
        if mode == "control" and name == "checked":
            if len(row["ref_wall_samples_ms"]) != 2 or row["wall_speedup"] is None:
                raise ValueError("Missing default reference measurements")
        elif any(
            v is not None
            for k, v in row.items()
            if k.startswith("ref_") or k.endswith("_speedup")
        ):
            raise ValueError("Spurious reference data")
    return {
        "calls": calls,
        "verified": {k: row["verified"] for k, row in indexed.items()},
    }


def probe(control_only):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        repo = folder / "verify-names"
        shutil.copytree(MODEL, repo / "torch-universal")
        (repo / "benchmarks").mkdir()
        modes = ["control"] if control_only else ["control", "skip", "broken"]
        return {mode: run(folder, mode) for mode in modes}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--control-only",
        action="store_true",
        help="Use this with the unmodified development CLI",
    )
    print(json.dumps(probe(p.parse_args().control_only), sort_keys=True))
