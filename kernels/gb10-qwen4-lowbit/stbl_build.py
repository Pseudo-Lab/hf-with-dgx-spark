"""Build a pinned STBLarge checkout for local comparisons inside Bubblewrap."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile
from pathlib import Path

import check_checkpoint as checkpoint
import evidence as ev

UPSTREAM = "79f14689a4fc690c6599b6942b39e93d89ed3617"
TREE = "947e9b738c366a75a1c63bede1bf8fbb454c2011"
HERE = Path(__file__).resolve().parent
DRIVER = HERE / "stbl_driver.py"
TARGETS = ("f12conv", "f12resconv", "libstbl.so")
ARTIFACTS = {f"target.f11/L{i:02d}.f11" for i in range(41)} | {
    "target.f11/exc.bin",
    "target.f11/index.bin",
    "target.f11/f11.manifest",
    "target.f11res/res.bin",
    "target.f11res/res.manifest",
}
ENV = {
    "HOME": "/tmp",
    "PATH": "/usr/local/cuda/bin:/usr/bin:/bin",
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "LC_ALL": "C.UTF-8",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sandbox(work, model=None, *, infer=False):
    # Linux on aarch64 with CUDA installed in /usr/local/cuda. No host HOME,
    # network, inherited secrets, writable checkout or model for inference.
    cmd = [
        "bwrap",
        "--unshare-pid",
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "lib",
        "--symlink",
        "usr/bin",
        "bin",
        "--symlink",
        "usr/sbin",
        "sbin",
        "--ro-bind",
        "/etc/ld.so.cache",
        "/etc/ld.so.cache",
        "--ro-bind",
        "/etc/alternatives",
        "/etc/alternatives",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/run",
    ]
    for key, value in ENV.items():
        cmd.extend(["--setenv", key, value])
    cmd.extend(
        [
            "--bind" if model is None else "--ro-bind",
            work / "build",
            "/src",
            "--chdir",
            "/src/stbl",
        ]
    )
    if model is None:
        ev.check(not infer, "Missing model")
        return cmd + ["--"]
    cmd.extend(["--ro-bind" if infer else "--bind", work / "artifacts", "/art"])
    for name in sorted((*checkpoint.SHARDS, *checkpoint.SMALL)):
        src = (model / name).resolve(strict=True)
        ev.check(src.is_file(), "Missing model file")
        cmd.extend(["--ro-bind", src, "/model/" + name])
    if not infer:
        return cmd + ["--"]

    import numpy

    packages = Path(numpy.__file__).resolve().parent.parent
    py = Path(sys.executable).resolve()
    pyroot = py.parent.parent
    ev.check(
        py.parent.name == "bin" and py.name.startswith("python"),
        "Use a standalone CPython interpreter",
    )
    cmd.extend(
        [
            "--ro-bind",
            pyroot,
            "/py",
            "--ro-bind",
            packages / "numpy",
            "/libpy/numpy",
            "--ro-bind",
            packages / "numpy.libs",
            "/libpy/numpy.libs",
            "--ro-bind",
            DRIVER,
            "/driver.py",
            "--setenv",
            "PYTHONPATH",
            "/libpy",
            "--setenv",
            "PYTHONNOUSERSITE",
            "1",
            "--setenv",
            "CUDA_VISIBLE_DEVICES",
            "0",
            "--setenv",
            "LD_LIBRARY_PATH",
            "/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu",
            "--ro-bind",
            "/sys",
            "/sys",
        ]
    )
    for name in (
        "nvidiactl",
        "nvidia0",
        "nvidia-uvm",
        "nvidia-uvm-tools",
        "nvidia-modeset",
    ):
        node = Path("/dev") / name
        if node.is_char_device():
            cmd.extend(["--dev-bind", node, node])
    return cmd + ["--", "/py/bin/" + py.name, "-Bsu", "/driver.py"]


def run_text(*args):
    return subprocess.check_output(args, text=True).strip()


def repo(repo_path):
    def rev(ref):
        return run_text(
            "git", "--no-replace-objects", "-C", repo_path, "rev-parse", ref
        )

    ev.check(
        rev("HEAD") == UPSTREAM and rev("HEAD^{tree}") == TREE,
        "Different STBLarge release",
    )


def compile_stock(repo_path, work):
    repo(repo_path)
    src = work / "build"
    src.mkdir(parents=True)
    with subprocess.Popen(
        ["git", "--no-replace-objects", "-C", repo_path, "archive", UPSTREAM],
        stdout=subprocess.PIPE,
    ) as git:
        with tarfile.open(fileobj=git.stdout, mode="r|") as tar:
            tar.extractall(src, filter="data")
        ev.check(git.wait() == 0, "Source extraction failed")
    (src / "stbl/REVISION").write_text(UPSTREAM[:12] + "\n")
    for targets in (TARGETS[:2], TARGETS[2:]):
        subprocess.run(
            [*sandbox(work), "make", "ARCH=sm_121", "-j3", *targets], check=True
        )


def convert(model, work):
    recipe = ev.read(work / "build/stbl/models/qwen4_moe/model.json")
    ev.check(recipe["revision"] == checkpoint.REVISION, "Wrong model revision")
    jobs = {v["name"]: v for v in recipe["convert"]}
    args = jobs["f11res"]["run"]
    patterns = args[args.index("{ckpt}.f11res") + 1 :]
    ev.check(
        len(patterns) == 23 and len(recipe["expert_tensors"]) == 4,
        "Wrong conversion recipe",
    )
    (work / "artifacts").mkdir()
    common = ["--tag", UPSTREAM[:12], "--model-type", "qwen4_moe", "/model"]
    cmd = sandbox(work, model)
    subprocess.run(
        [
            *cmd,
            "./f12conv",
            "--format",
            "f11",
            "--threads",
            "5",
            *common,
            "/art/target.f11",
            *recipe["expert_tensors"],
        ],
        check=True,
    )
    subprocess.run(
        [
            *cmd,
            "./f12resconv",
            "--format",
            "f11",
            *common,
            "/art/target.f11res",
            *patterns,
        ],
        check=True,
    )


def outputs(work):
    root = work / "artifacts"
    files = {}
    for k in sorted(ARTIFACTS):
        path = root / k
        ev.check(path.is_file() and not path.is_symlink(), "Missing packed file")
        files[k] = [path.stat().st_size, digest(path)]
    return files


def metadata(work):
    import numpy

    src = work / "build"
    binary = {n: digest(src / "stbl" / n) for n in TARGETS}
    python = {str(p.relative_to(src)): digest(p) for p in (src / "stbl").rglob("*.py")}
    return {
        "revision": UPSTREAM,
        "tree": TREE,
        "target": "sm_121",
        "compiler": run_text(*sandbox(work), "nvcc", "--version").splitlines()[-1],
        "host": run_text(*sandbox(work), "g++", "-dumpfullversion"),
        "machine": platform.machine(),
        "programs": binary,
        "engine_python": ev.fingerprint(python),
        "builder": digest(Path(__file__)),
        "driver": digest(DRIVER),
        "interpreter": platform.python_version(),
        "numpy": numpy.__version__,
    }


def stamp(root, names):
    # A local consistency guard between the full hash pass and the two runs.
    # Never publish machine-specific inode numbers or paths.
    seen = {}
    for name in sorted(names):
        stat = (root / name).stat()
        seen[name] = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns]
    return ev.fingerprint(seen)


def snapshots(model, work):
    return [
        stamp(model, (*checkpoint.SHARDS, *checkpoint.SMALL)),
        stamp(work / "artifacts", ARTIFACTS),
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument(
        "--audit-only", action="store_true", help="Rehash an existing build and weights"
    )
    a = p.parse_args()
    os.umask(0o077)
    repo(a.repo)
    before = stamp(a.model, (*checkpoint.SHARDS, *checkpoint.SMALL))
    original = checkpoint.verify(a.model)
    if not a.audit_only:
        compile_stock(a.repo, a.work)
        convert(a.model, a.work)
    snapshot = snapshots(a.model, a.work)
    record = {
        "build": metadata(a.work),
        "files": outputs(a.work),
        "original": original,
        "snapshot": snapshot,
    }
    ev.check(
        snapshot[0] == before and snapshot == snapshots(a.model, a.work),
        "Weights changed during audit",
    )
    dest = a.work / "stbl.json"
    if dest.exists():
        ev.check(ev.read(dest) == record, "Changed files. Use a fresh work directory")
    else:
        with dest.open("x") as f:
            json.dump(record, f, sort_keys=True, indent=2)
    print("Verified", ev.fingerprint(record))


if __name__ == "__main__":
    main()
