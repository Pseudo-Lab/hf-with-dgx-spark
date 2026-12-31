"""Reproduce a hidden verification failure with the 0.19.1 wheel on CPU."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

from check_hf_output_records import HERE, RUNNER, STABLE_CLI, expected

CLI = Path("kernels/src/kernels/_internals/cli/benchmark.py")
PROBE = HERE / "check_hf_snapshot_output.py"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report(rows, fixed):
    want = expected("cpu", "stock", fixed, stable=True)
    # Torch's version string can include a machine-specific CUDA suffix.
    # We only claim a local reproduction if the source and all decisions match.
    want["torch"] = rows["torch"]
    if (
        not isinstance(rows["torch"], str)
        or not rows["torch"]
        or json.dumps(rows, sort_keys=True, allow_nan=False)
        != json.dumps(want, sort_keys=True, allow_nan=False)
    ):
        raise ValueError("The local benchmark or verification decisions differ")
    rejected = [
        v["mode"] for v in rows["rows"] if v["case"] == "large" and v["rejected"]
    ]
    return f"{'patched' if fixed else 'release'}   {len(rejected)}/5   {', '.join(rejected)}"


def main():
    wheel = distribution("kernels")
    root = Path(wheel.locate_file("kernels"))
    source = root / "_internals/cli/benchmark.py"
    if (
        wheel.version != "0.19.1"
        or digest(source) != STABLE_CLI["stock"]
        or digest(PROBE) != RUNNER
    ):
        raise ValueError(
            "Use the official kernels 0.19.1 wheel and the original CPU probe"
        )
    with TemporaryDirectory() as td:
        folder = Path(td)
        # Import Python and the ABI3 module from a disposable copy. The
        # patch can only touch one Python source within this directory.
        shutil.copytree(
            root,
            folder / "kernels/src/kernels",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("GIT_", "HF_", "HUGGING_FACE_", "KERNELS_"))
        }
        env.update(
            PYTHONPATH=str(folder / "kernels/src"),
            HF_HOME=td,
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            CUDA_VISIBLE_DEVICES="",
            GIT_CEILING_DIRECTORIES=str(folder.parent),
        )
        outputs = []
        for fixed in (False, True):
            if fixed:
                subprocess.run(
                    [
                        "git",
                        "apply",
                        f"--include={CLI.as_posix()}",
                        str(HERE / "benchmark-snapshot.diff"),
                    ],
                    cwd=folder,
                    env=env,
                    check=True,
                )
            if digest(folder / CLI) != STABLE_CLI["stock-snap" if fixed else "stock"]:
                raise ValueError("The copied CLI differs from the tested source")
            cmd = [sys.executable, "-BPs", str(PROBE), "cpu"]
            if fixed:
                cmd.append("--snapshot")
            run = subprocess.run(
                cmd, check=False, cwd=folder, env=env, capture_output=True, text=True
            )
            if run.returncode:
                raise RuntimeError(run.stderr)
            data = json.loads(run.stdout)
            outputs.append(report(data, fixed))
        if digest(source) != STABLE_CLI["stock"]:
            raise ValueError("The installed CLI changed")
    print("kernels", wheel.version, "torch", data["torch"], "CPU")
    print("Rejected 1.25 instead of 1.0")
    print(*outputs, sep="\n")


if __name__ == "__main__":
    main()
