"""Check a constant-time empty MMA substitution on one pinned GB10 toolchain."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import evidence as ev
import summarize

PACKAGE = ev.HERE.parent / "gb10-qwen4-attention"
HERE = Path(__file__).resolve()
OUTPUT = ev.OUT.parent / "zero-mma.json"
# Packed pairs: +0, -0, -1, -2**32, both extrema, minimum
# subnormals with mixed signs, and mixed signs of 1.
WORDS = (
    0,
    0x80008000,
    0xBF80BF80,
    0xCF80CF80,
    0x4F80CF80,
    0x100018001,
    0x80018001,
    0x13F803F80,
)
IMAGE = "31743867ad6bf889d299a20991532081e04423c19a29cc65803950cc0ae09351"


def sources():
    names = [
        "src/device.rs",
        "src/attend.rs",
        "src/tiles.rs",
        "probes/zero.rs",
        "compile.sh",
        "Cargo.toml",
        "Cargo.lock",
        "torch-ext/gb10_qwen4_attention/membership.py",
    ]
    return [HERE, *[PACKAGE / k for k in names]]


def compile_ptx():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for name in ("Cargo.toml", "Cargo.lock", "compile.sh"):
            shutil.copyfile(PACKAGE / name, path / name)
        shutil.copytree(PACKAGE / "src", path / "src")
        shutil.copyfile(PACKAGE / "probes/zero.rs", path / "src/zero.rs")
        with (path / "src/device.rs").open("a") as f:
            f.write("mod zero;\n")
        ptx = path / "torch-ext/gb10_qwen4_attention/device.ptx"
        ptx.parent.mkdir(parents=True)
        subprocess.run(
            ["bash", "compile.sh"],
            check=True,
            cwd=path,
            env={**os.environ, "CARGO_NET_OFFLINE": "true"},
        )
        data = ptx.read_bytes()
    ev.check(hashlib.sha256(data).hexdigest() == IMAGE, "Recompiled probe differs")
    return data


def record(data):
    import torch
    from cuda.bindings import driver as cu
    from gb10_qwen4_attention import membership as m

    ev.check(
        Path(m.__file__).resolve() == sources()[-1],
        "Import from the local attention torch-ext directory",
    )
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ev.ROOT, text=True
    ).strip()
    files = {
        p.relative_to(ev.ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sources()
    }
    ev.check(
        torch.cuda.get_device_capability() == (12, 1)
        and torch.cuda.get_device_name() == "NVIDIA GB10",
        "Expected GB10",
    )
    info = {
        "commit": commit,
        "source": files,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "gpu": torch.cuda.get_device_name(),
        "ptx": hashlib.sha256(data).hexdigest(),
    }
    torch.zeros(1, device="cuda")
    mod = m._checked(cu.cuModuleLoadData(data + b"\0"))
    try:
        for name, blocks, size, fields, values in (
            ("check_accum", 65536, 2**24, 5, WORDS),
            ("check_zero", 8192, 65536, 4, range(0, 0x5000, 1024)),
        ):
            info[name] = []
            fn = m._checked(cu.cuModuleGetFunction(mod, name.encode()))
            buf = torch.empty(fields, size, dtype=torch.int32, device="cuda")
            for v in values:
                buf.fill_(-1)
                m._launch(fn, blocks, 256, buf, control=v)
                row = [
                    v,
                    *buf[:3].sum(1).tolist(),
                    int((buf[3].long() & 0xFFFFFFFF).amin()),
                ]
                if fields == 5:
                    row.append(int(buf[4].sum()))
                info[name].append(row)
    finally:
        m._checked(cu.cuModuleUnload(mod))
    return info


def audit(info, git):
    commit = info["commit"]
    ev.check(
        re.fullmatch(r"[0-9a-f]{40}", commit) and info["ptx"] == IMAGE, "Wrong probe"
    )
    ev.check(
        (info["gpu"], info["torch"], info["cuda"])
        == ("NVIDIA GB10", "2.14.1+cu130", "13.0"),
        "Different platform",
    )
    files = info["source"]
    ev.check(
        set(files) == {p.relative_to(ev.ROOT).as_posix() for p in sources()},
        "Incomplete probe source",
    )
    for name, digest in files.items():
        ev.sha(digest)
        if git:
            ev.check(
                summarize.historical(commit, ev.ROOT / name) == digest,
                "Wrong source " + name,
            )
    valid = 2**32 - 2**24
    for v, row in zip(WORDS, info["check_accum"], strict=True):
        ev.check(
            all(type(x) is int for x in row) and row == [v, valid, 1, 1, 0x80000000, 0],
            "Changed accumulator or four-to-one mismatch",
        )
    total = 0
    subnormal = 0
    for v, row in zip(range(0, 0x5000, 1024), info["check_zero"], strict=True):
        count = 0x3F81 * min(1024, 0x4F81 - v)
        ev.check(
            all(type(x) is int for x in row)
            and 0 <= row[3] <= count
            and row == [v, count, 0, row[3], 0xFFFFFFFF],
            "Unexpected zero in uniform fragments",
        )
        total += count
        subnormal += row[3]
    ev.check(
        subnormal == 42722422 and total == 330878721, "Wrong probability/value sweep"
    )
    return {
        "finite_per_case": valid,
        "patterns": len(WORDS),
        "uniform_fragments": total,
        "subnormal_results": subnormal,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, nargs="?", default=OUTPUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--recompile", action="store_true")
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    if a.record:
        info = record(compile_ptx())
        print(audit(info, True))
        with a.path.open("x") as f:
            f.write(json.dumps(info, sort_keys=True, indent=2) + "\n")
    else:
        print(audit(ev.read(a.path), a.git))
        if a.recompile:
            compile_ptx()
