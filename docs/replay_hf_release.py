"""Replay a frozen GB10 HF suite using local builds and temporary HF source copies.

Python 3.12. Treat the supplied kernels, Python modules and extension as code.
No download, installation, Hub credentials, upload or original checkout edits.
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_release as audit
import check_hf_snapshot as hub
from check_hf_release import check, hf

CLI = Path("kernels/_internals/cli/benchmark.py")
# Import from one source and its own distribution metadata in a fresh
# interpreter. In particular, an installed stable version must never label
# an experimental run. Preflight uses the very same import path.
BOOT = """
import hashlib,sys
from pathlib import Path
tree,version,digest,operation=sys.argv[1:5]
if tree:
    sys.path.insert(0,tree)
import kernels
from kernels._internals.cli import benchmark, main
if kernels.__version__ != version:
    raise ValueError(f"Expected kernels {version}, observed {kernels.__version__}")
if tree:
    path=Path(benchmark.__file__).resolve()
    if path!=Path(tree)/"kernels/_internals/cli/benchmark.py" or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError("Wrong benchmark implementation")
if operation=="discover":
    sys.path.insert(0,sys.argv[5])
    import check_hf_release as a, json
    methods=a.discover(Path(sys.argv[6]))
    Path("manifest.json").write_text(json.dumps(methods,sort_keys=True,indent=2)+"\\n")
elif operation=="benchmark":
    sys.argv=["kernels", *sys.argv[4:]]
    sys.exit(main())
elif operation!="prepare":
    raise ValueError("Unknown HF operation")
"""


def env(folder):
    data = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "HUGGINGFACE_HUB_TOKEN",
            "HF_TOKEN_PATH",
            "PYTHONPATH",
        }
    }
    data.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HOME=str(folder / "home"),
        KERNELS_CACHE=str(folder / "cache"),
    )
    return data


def prepare(directory, checkout, development):
    """Use only files pinned by commit, plus a locally built extension and metadata."""
    audit.confirm(True, checkout)
    blob = hf.git(
        checkout,
        "archive",
        hf.TORCH216,
        "kernels/src",
        "kernels/tests/test_cli_benchmark.py",
        "kernels/pyproject.toml",
        "docs/source/cli-benchmark.md",
    )
    clients = {}
    for name, expected in audit.RUNNERS.items():
        if name == "stable":
            clients[name] = ("", expected, "")
            continue
        base = directory / name
        base.mkdir()
        with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
            archive.extractall(base, filter="data")
        package = base / "kernels"
        info = tomllib.loads((package / "pyproject.toml").read_text())["project"]
        version = info["version"]
        check(
            info["name"] == "kernels" and version == audit.DEVICES["kernels_version"],
            "Unexpected package",
        )
        tree = package / "src"
        if name == "exact":
            for key in audit.ORDER:
                hf.git(
                    base, "apply", "-", stdin=(hf.DOCS / (key + ".diff")).read_bytes()
                )
        check(
            hashlib.sha256((tree / CLI).read_bytes()).hexdigest() == expected,
            "Wrong CLI digest",
        )
        metadata = f"kernels-{version}.dist-info/METADATA"
        native = "kernels/_rust.abi3.so"
        for part in (metadata, native):
            path = tree / part
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(hub.read(development / part))
        clients[name] = (str(tree), version, expected)
    return clients


def invoke(client, cwd, operation, *extra, visible=False):
    cmd = [sys.executable, "-IB", "-c", BOOT, *client, operation, *map(str, extra)]
    if visible:
        subprocess.run(cmd, check=True, cwd=cwd, env=env(cwd))
        return
    with (
        (cwd / "timing.jsonl").open("xb") as stdout,
        (cwd / "cli.log").open("xb") as stderr,
    ):
        subprocess.run(
            cmd, check=True, cwd=cwd, env=env(cwd), stdout=stdout, stderr=stderr
        )


def stage(packages, root):
    """Copy only the reviewed build payload. Verify inventories before imports."""
    for name, digest in audit.SCRIPTS.items():
        _, rev, files = hub.package(packages / name)
        check(rev == audit.COMMIT, "Rebuild the four packages at " + audit.COMMIT)
        check(
            hashlib.sha256(files["benchmarks/benchmark.py"]).hexdigest() == digest,
            "Wrong local benchmark",
        )
        for path, data in files.items():
            rel = path.removeprefix("build/") if path != "README.md" else "CARD.md"
            dst = root / name / "build" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)


def run(a, tmp):
    clients = prepare(tmp, a.checkout, a.development)
    root = tmp / "packages"
    stage(a.packages, root)
    out = a.output
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for label, client in clients.items():
        invoke(client, out, "prepare", visible=True)
        print(label, client[1], client[2][:12], flush=True)
    invoke(
        clients["exact"],
        out,
        "discover",
        Path(__file__).resolve().parent,
        root,
        visible=True,
    )
    methods = audit.read(out / "manifest.json")
    check(audit.digest(methods) == audit.METHODS, "Changed workloads")
    print(sum(map(len, methods.values())), "reviewed workloads", flush=True)
    if not a.execute:
        return
    for label in ("exact", "stock", "stable"):
        client = clients[label]
        for name in audit.SCRIPTS:
            if a.package and a.package != name:
                continue
            folder = out / label / name
            folder.mkdir(parents=True)
            # Use a disposable copy per command. The loader may write cache files.
            shutil.copytree(root / name / "build", folder / "package")
            flags = []
            if label != "stable":
                flags = ["--output", "records.jsonl"]
                (folder / "runner").write_text(client[2] + "\n")
            invoke(
                client,
                folder,
                "benchmark",
                "./package",
                "--iterations",
                audit.ITERS,
                "--warmup",
                1,
                "--json",
                *flags,
            )
            mirror = (folder / "records.jsonl").read_text() if flags else None
            rows = audit.normalize(
                (folder / "timing.jsonl").read_text(),
                mirror,
                label,
                name,
                methods[name],
            )
            print(label, name, len(rows), "verified", flush=True)
    if a.package:
        print("Single-package check only", a.package)
        return
    data = audit.collect(out)
    print(audit.verify(data))
    (out / "release.json").write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "development", "packages", "output"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument(
        "--execute", action="store_true", help="Run CUDA measurements after preflight"
    )
    p.add_argument(
        "--package", choices=audit.SCRIPTS, help="Limit GPU calls to one package"
    )
    args = p.parse_args()
    if args.package and not args.execute:
        p.error("--package requires --execute")
    with tempfile.TemporaryDirectory() as tmp:
        run(args, Path(tmp).resolve())


if __name__ == "__main__":
    main()
