"""Check the integer-index reproducer or replay the saved CLI decisions offline."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "reports/qwen4-gb10/gb10-01/hf-integer.json"
CASES = ("swap", "outside", "small", "correct")
VERSIONS = {
    "release": "a5359c855940c071854a2c82454b8bf93a5c61ebaebe23953a6ea98af5ac2cf4",
    "wheel": "a6c315e606d94d50e8db0cb644cd13478b9bbf44a14bc89dfb6efa6f4a19cd10",
    "stock": "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
    "exact": "a9b8d9f6576974aec1e12d7482acb23d3892d66b6711bf0cadd59504c62b908c",
}
DEV = "9f1bae569e546733c50e822c883962b1c8e71ba3"
ASSETS = {
    "../benchmark-integer.diff": "c51487416231f4abd8a9e871e7712d38f72b90d0231650108133dda4274b98c7",
    "benchmarks/benchmark.py": "bcc99aa11c23be9952dbf5e7a09fd6d8ce3ed7462c348fee49cc391bad7b4c0d",
    "torch-universal/__init__.py": "25a250a58360981b3ac2ec0e79d54a6f9755abed44efe5e21afa32c8d84548ae",
    "torch-universal/metadata.json": "42d032a15ba71b85e8fd8864bf62aeab39ac74e37867a60306031c05269c1349",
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
    if name == "correct":
        return "verified"
    if fixed or name == "small":
        return "rejected"
    return "false pass"


def check(name, fixed, status, output, log, *, device=None, release=None):
    if device is not None:
        require(f"Running Indices on {device}" in log, "Unexpected device")
    what = outcome(name, fixed)
    if what == "rejected":
        require(
            status == 1
            and not output.strip()
            and "Verification failed for ids" in log.splitlines(),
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
            d["params"] == {"case": name, "rows": 248320} and d["warmup"] == 1,
            "Unexpected workload",
        )
    require(
        key == "Indices.ids"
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
    print("32 CLI calls, 8 false passes before the patch, 0 after")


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
            env={**env, "INDEX_CASE": case},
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
        help="Expect exact integer checks in the installed CLI",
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
