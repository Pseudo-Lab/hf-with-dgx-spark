"""Rebuild the two exploratory SM121 projection sweeps in an empty directory."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = "9381715cfcc14b9d9682a045dcbfc0e3c5e053f2"
MODULES = {"expert": "crest", "attention": "narrow_bf"}
BASE = "3bb083a971de3a7978d4ee3003b221f44a26bb5701eff41d919db3a2a3b75f35"
INPUTS = {
    "expert": [
        "3c556e5560e275f1c4b5dc4f14ff08559affda9dc537df213fcbdc828322f6a0",
        "f37732d75aeaf38000a8de48f5bec23ac4dee46788e7370aedd6954f856f2865",
    ],
    "attention": [
        "2459a9aafafacb3ea544db553cf0fd0f4e43a1bc88c79e4bd1bd26448505d729",
        "fb6d622b958b8746da4059ec5ebc48ff9b3ba20fa7ddc199141c06542e8d7bc9",
    ],
}
EXPECTED = {
    "expert": (
        "8b555a8f33fe7b73b4c1a7a13a443af52dbe4e7348500f0d7a2ba8ab40d5ada7",
        "c99a1741317d2dfce2c47405920425ba143f61b56a9a8993f50228dcfae062d3",
    ),
    "attention": (
        "86167860f0d6bb7953224b58f7149fa398ad30289d876a144e6b55e4ba9de9bf",
        "0edcd5537efa78257d7598a3908a4f5a4ee54e5d1a318ff68369d75040420f46",
    ),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble(source, path, kind):
    """Import only the named building blocks of the pinned Rust crate."""

    def part(name, start, end):
        lines = (source / "src" / (name + ".rs")).read_text().splitlines()
        return "\n".join(lines[start - 1 : end])

    chunks = [part("device", 5, 16), part("device", 68, 77)]
    if kind == "expert":
        chunks += ["mod experts {", part("experts", 4, 24), "}"]
    else:
        chunks += [
            "#[allow(dead_code,unused_imports)] mod rows {",
            part("rows", 3, 47),
            part("rows", 72, 141),
            "}",
            "#[allow(dead_code,unused_imports)] mod exponent {",
            "use super::ld;",
            part("exponent", 19, 87),
            part("exponent", 257, 398),
            "}",
            "mod paired_panel{use core::arch::asm;",
            part("paired_panel", 15, 27),
            "}",
        ]
    name = MODULES[kind]
    chunks.append(f"mod {name};")
    (path / "src").mkdir(parents=True)
    (path / "torch-ext/gb10_qwen4_lowbit").mkdir(parents=True)
    for item in ("Cargo.toml", "Cargo.lock", "compile.sh"):
        shutil.copyfile(source / item, path / item)
    shutil.copyfile(HERE / (name + ".rs"), path / "src" / (name + ".rs"))
    shutil.copyfile(HERE / (kind + ".json"), path / "plans.json")
    dev = path / "src/device.rs"
    dev.write_text("\n".join(chunks) + "\n")
    subprocess.run(["rustfmt", "--edition", "2021", dev], check=True)
    if sha(dev) != EXPECTED[kind][1] or sha(path / "src" / (name + ".rs")) != sha(
        HERE / (name + ".rs")
    ):
        raise ValueError("Different CUDA Rust sources")


def run(a):
    kind = a.kind
    source = a.source.resolve()
    path = a.folder.resolve()

    def git(*args):
        return subprocess.check_output(["git", "-C", source, *args], text=True).strip()

    if git("rev-parse", "HEAD") != REV or git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError("Use a clean checkout of the pinned kernel build")
    if [sha(HERE / (kind + ".json")), sha(HERE / (MODULES[kind] + ".rs"))] != INPUTS[
        kind
    ]:
        raise ValueError("Search grid or module changed")
    if sha(source / "torch-ext/gb10_qwen4_lowbit/device.ptx") != BASE:
        raise ValueError("Baseline kernel changed")
    path.mkdir(parents=True, exist_ok=False)
    assemble(source, path, kind)
    if a.prepare_only:
        return
    env = os.environ.copy()
    env.update(
        HF_HUB_OFFLINE="1",
        CARGO_NET_OFFLINE="true",
        GB10_SOURCE=str(source),
        GB10_WORK=str(path),
        PYTHONPATH=str(source),
        PYTORCH_ALLOC_CONF="per_process_memory_fraction:0.30",
    )
    subprocess.run(["bash", "compile.sh"], cwd=path, env=env, check=True)
    ptx = path / "torch-ext/gb10_qwen4_lowbit/device.ptx"
    if sha(ptx) != EXPECTED[kind][0]:
        raise ValueError("Kernel build changed")
    if a.build_only:
        return
    if a.root is None:
        raise ValueError("Specify the pinned local checkpoint")
    if sha(source / "build/torch-cuda/device.ptx") != BASE:
        raise ValueError("Build the pinned HF kernels first")
    env.update(CKPT=str(a.root.resolve()), GB10_DATA=str(a.data.resolve()))
    cmd = [sys.executable, "-Bu", str(HERE / (kind + ".py"))]
    prefix = "crest_" if kind == "expert" else "narrow_bf_"
    args = [
        "compute-sanitizer",
        "--tool",
        "memcheck",
        "--kernel-name",
        "regex=^" + prefix,
        "--report-api-errors",
        "no",
        "--error-exitcode",
        "45",
    ]
    log = path / "memcheck.log"
    with log.open("x") as f:
        subprocess.run(
            [*args, *cmd, "memcheck"],
            env=env,
            cwd=source,
            check=True,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    text = log.read_text()
    if not ("ERROR SUMMARY: 0 errors" in text and "done" in text.splitlines()) or any(
        s in text for s in ("No attachable process", "No kernels were")
    ):
        raise ValueError("Incomplete memcheck")
    subprocess.run(cmd, env=env, cwd=source, check=True)
    print(kind, sha(ptx), json.loads((path / "timing.json").read_bytes()).keys())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=tuple(MODULES))
    p.add_argument(
        "source", type=Path, help="Pinned kernels/gb10-qwen4-lowbit with HF build"
    )
    p.add_argument("folder", type=Path, help="Fresh build and results directory")
    p.add_argument("--root", type=Path)
    p.add_argument(
        "--data",
        type=Path,
        default=HERE.parents[2] / "reports" / "qwen4-gb10" / "gb10-01",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--build-only", action="store_true")
    run(p.parse_args())
