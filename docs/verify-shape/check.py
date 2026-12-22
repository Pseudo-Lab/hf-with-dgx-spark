"""Check the shape reproducer or replay the saved CLI decisions offline."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "reports/qwen4-gb10/gb10-01/hf-shape.json"
CASES = ("missing", "squeeze", "empty", "different", "correct", "close")
VERSIONS = {
    "release": "a5359c855940c071854a2c82454b8bf93a5c61ebaebe23953a6ea98af5ac2cf4",
    "wheel": "cd58a823ec5568cb1174c4561bdb827c8535f023290f92e501d9cd0be42c9984",
    "stock": "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
    "exact": "33265c736c44e0c28ef50256038c99cdd3b1f2976d8bcc8aabe08cd92597be35",
}
DEV = "4bba8ae1dcd4aa65b15bd0e154690f50476e1b01"
ASSETS = {
    "../benchmark-shape.diff": "0b8ca0a6653cf567aa122d48e1147707be51f16e2737e428ce153694ee832b1f",
    "benchmarks/benchmark.py": "276a778d3f72d4de30e927ddc32a0a29d33163383b668329b95a3a6791e9abe1",
    "torch-universal/__init__.py": "1c0a011c0feae72a538854628abfeede41a04d6af49a8cb3d976dbe451ac2eb7",
    "torch-universal/metadata.json": "927771cea2b7a2d22b57065c87fb67ae5a6485baffd10a14ce3598303fd645b9",
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sources():
    for name, digest in ASSETS.items():
        require(
            hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest,
            "Changed " + name,
        )


def outcome(name, fixed):
    require(name in CASES, "Unknown trial")
    if name in ("correct", "close"):
        return "verified"
    if fixed or name == "different":
        return "rejected"
    return "false pass"


def check(name, fixed, status, output, log, *, device=None, release=None):
    if device is not None:
        require(f"Running Shape on {device}" in log, "Unexpected device")
    what = outcome(name, fixed)
    if what == "rejected":
        require(
            status == 1
            and not output.strip()
            and "Verification failed for copy" in log.splitlines(),
            "The CLI did not report the expected mismatch",
        )
        return what
    require(status == 0, "Unexpected failure for " + name)
    d = json.loads(output)
    legacy = "results" in d
    if release is not None:
        require(release == legacy, "Changed CLI format")
    if legacy:
        (row,) = d["results"]
        key = row["workload"]
        runner = d["machineInfo"]
        version = runner["pytorchVersion"]
        kernel, script = d["kernelCommitSha"], d["benchmarkScriptSha"]
        n = row["timingResults"]["iterations"]
    else:
        row = d
        key = d["benchmark"] + "." + d["workload"]
        runner = d
        version = d["torch_version"]
        kernel, script = d["kernel_sha"], d["benchmark_sha"]
        n = d["iterations"]
        require(
            d["params"] == {"case": name, "cols": 4} and d["warmup"] == 1,
            "Unexpected workload",
        )
    require(
        key == "Shape.copy"
        and row["verified"] is True
        and n == 2
        and kernel == ASSETS["torch-universal/__init__.py"][:7]
        and script == ASSETS["benchmarks/benchmark.py"],
        "Different CLI code or workload",
    )
    if device is not None:
        expected = (
            ("NVIDIA GB10", "CUDA 13.0", "2.14.1+cu130")
            if device == "cuda"
            else ("N/A", "CPU", "2.14.1+cpu")
        )
        require(
            (runner["gpu"], runner["backend"], version) == expected,
            "Changed torch build or device",
        )
    return what


def capture(root, devices=("cpu", "cuda")):
    result = {
        "runner_sha256": VERSIONS,
        "assets": ASSETS,
        "dev": DEV,
        "release": "0.19.1",
        "runs": {},
    }
    for device in devices:
        result["runs"][device] = {}
        for tool, sha in VERSIONS.items():
            path = root / device / tool
            require((path / "sha").read_text().strip() == sha, "Changed runner")
            decisions = {}
            for flag in CASES:

                def read(suffix, path=path, flag=flag):
                    return (path / (flag + "." + suffix)).read_text()

                decisions[flag] = check(
                    flag,
                    tool in ("exact", "wheel"),
                    int(read("rc")),
                    read("json"),
                    read("log"),
                    device=device,
                    release=tool in ("release", "wheel"),
                )
            result["runs"][device][tool] = decisions
    return result


def verify(d):
    runs = {
        device: {
            tool: {flag: outcome(flag, tool in ("exact", "wheel")) for flag in CASES}
            for tool in VERSIONS
        }
        for device in ("cpu", "cuda")
    }
    require(
        d
        == {
            "runner_sha256": VERSIONS,
            "assets": ASSETS,
            "dev": DEV,
            "release": "0.19.1",
            "runs": runs,
        },
        "Different verification decisions",
    )
    print("48 CLI calls, 12 false passes before the patch, 0 after")


def run(fixed):
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for name in (
        "LOCAL_KERNELS",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_TOKEN_PATH",
    ):
        env.pop(name, None)
    for case in CASES:
        result = subprocess.run(
            [
                "kernels",
                "benchmark",
                str(HERE),
                "--warmup",
                "1",
                "--iterations",
                "2",
                "--json",
            ],
            env={**env, "SHAPE_CASE": case},
            check=False,
            capture_output=True,
            text=True,
        )
        print(
            case,
            check(case, fixed, result.returncode, result.stdout, result.stderr),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Run the installed CLI")
    mode.add_argument(
        "--capture", type=Path, help="Collect the two offline CLI matrices"
    )
    p.add_argument(
        "--fixed",
        action="store_true",
        help="Expect shape checks in the installed CLI",
    )
    a = p.parse_args()
    if a.fixed and not a.live:
        p.error("--fixed requires --live")
    sources()
    if a.live:
        run(a.fixed)
    else:
        if a.capture:
            measured = capture(a.capture)
            verify(measured)
            OUT.write_text(json.dumps(measured, indent=2, sort_keys=True) + "\n")
        verify(json.loads(OUT.read_text()))
