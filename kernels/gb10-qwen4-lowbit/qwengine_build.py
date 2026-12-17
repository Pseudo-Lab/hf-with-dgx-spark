"""Build an in-process driver with an unmodified, pinned qwengine checkout."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

UPSTREAM = "40c0f48d412d5ba582bab9be8947e54bb14d8a61"
DRIVER = Path(__file__).with_name("qwengine_driver.cpp").resolve()
PROJECT = """cmake_minimum_required(VERSION 3.28)
project(peer LANGUAGES C CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_subdirectory("${SOURCE}" upstream EXCLUDE_FROM_ALL)
add_executable(qw_peer "${DRIVER}")
target_link_libraries(qw_peer PRIVATE qwengine_engine)
"""


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(source, out, jobs):
    def git(*args):
        return subprocess.check_output(["git", "-C", source, *args], text=True).strip()

    if git("rev-parse", "HEAD") != UPSTREAM or git("status", "--porcelain"):
        raise RuntimeError("Use a clean checkout at " + UPSTREAM)
    if jobs < 1 or out == source or out.is_relative_to(source):
        raise ValueError("Use a separate build directory and positive job count")
    out.mkdir(exist_ok=True, parents=True)
    cuda = Path(os.environ["CUDA_HOME"]).resolve()
    compiler = cuda / "bin/nvcc"
    info = subprocess.check_output([compiler, "--version"], text=True).splitlines()
    (out / "CMakeLists.txt").write_text(PROJECT, encoding="utf-8")
    subprocess.run(
        [
            "cmake",
            "-S",
            out,
            "-B",
            out / "build",
            "-G",
            "Unix Makefiles",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CUDA_ARCHITECTURES=121a",
            "-DCMAKE_CUDA_COMPILER=" + str(compiler),
            "-DCUDAToolkit_ROOT=" + str(cuda),
            "-DSOURCE=" + str(source),
            "-DDRIVER=" + str(DRIVER),
        ],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", out / "build", "--target", "qw_peer", "-j", str(jobs)],
        check=True,
    )
    if git("rev-parse", "HEAD") != UPSTREAM or git("status", "--porcelain"):
        raise RuntimeError("Source changed while building")
    meta = {
        "revision": UPSTREAM,
        "tree": git("rev-parse", "HEAD^{tree}"),
        "compiler": info[-1],
        "machine": platform.machine(),
        "target": "121a",
        "driver": digest(DRIVER),
        "builder": digest(Path(__file__)),
        "binary": digest(out / "build" / "qw_peer"),
    }
    (out / "build.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    build(a.checkout.resolve(), a.output.resolve(), a.jobs)
