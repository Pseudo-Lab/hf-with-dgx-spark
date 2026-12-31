"""Link an ID-only driver against a dedicated, reviewed Sparkles checkout."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

UPSTREAM = "bf2a4200b581ca44c1eee9452d0b4f9660a45121"
DRIVER = Path(__file__).resolve().with_name("sparkles_driver.cpp")
OBJECTS = (
    "qwen4_engine",
    "dflash2",
    "qwen4_vision",
    "kernels_decode",
    "kernels_moe",
    "kernels_gdn_ple",
    "kernels_qsa",
    "kernels_prefill_hc",
    "kernels_sampler",
)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(source, cuda, dest):
    def capture(*args):
        return subprocess.check_output(args, text=True, cwd=source).strip()

    rev = capture("git", "rev-parse", "HEAD")
    if rev != UPSTREAM or capture(
        "git", "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError("Use the pinned, unchanged Sparkles checkout")
    if dest.exists():
        raise FileExistsError(dest)
    nvcc = cuda / "bin/nvcc"
    compiler = capture(nvcc, "--version").splitlines()
    if not any("release 13.5," in s for s in compiler):
        raise ValueError("Use CUDA 13.5")
    dest.mkdir(parents=True)
    objects = dest / "build"
    env = dict(os.environ, CUDA_HOME=str(cuda))
    cli = objects / "qwen4_engine"
    subprocess.run(
        [
            "make",
            "-j2",
            f"CUDA_HOME={cuda}",
            "ENABLE_INKLING2=0",
            f"BUILD_DIR={objects}",
            str(cli),
        ],
        check=True,
        cwd=source,
        env=env,
    )
    binary = dest / "gb10_peer"
    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            "-gencode",
            "arch=compute_121a,code=sm_121a",
            "-Isrc",
            "-Isrc/models/qwen4",
            "-Isrc/core",
            DRIVER,
            *(objects / "models/qwen4" / (name + ".o") for name in OBJECTS),
            f"-L{cuda}/lib64",
            "-Xlinker",
            f"-rpath,{cuda}/lib64",
            "-lcublasLt",
            "-lcublas",
            "-lpthread",
            "-o",
            binary,
        ],
        check=True,
        cwd=source,
        env=env,
    )
    record = {
        "revision": rev,
        "machine": platform.machine(),
        "compiler": compiler[-1],
        "driver": digest(DRIVER),
        "builder": digest(__file__),
        "cli": digest(cli),
        "binary": digest(binary),
        "objects": {k: digest(objects / "models/qwen4" / (k + ".o")) for k in OBJECTS},
    }
    (dest / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Built", record["cli"], record["binary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "cuda", "dest"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    build(args.source.resolve(), args.cuda.resolve(), args.dest.resolve())
