"""Exercise CPU TVM wheels produced by a reviewed local kernel-builder.

Uses uv for an isolated PEP 517 build and a fresh wheel consumer. Put
Cargo dependencies in the cache first. No Hub access is required.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

EXPECTED = "apache-tvm-ffi>=0.1.9,<0.2.0"
TEST = """
import importlib
from importlib.metadata import version
from pathlib import Path
import sys
import numpy as np

name=sys.argv[1]
mod=importlib.import_module(name)
if not Path(mod.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise RuntimeError("Imported from outside the test environment")
for n in (1, 2, 7, 64, 4097):
    x=np.linspace(-1, 1, n, dtype=np.float32)
    y=np.full_like(x, np.nan)
    mod.relu(x, y)
    if not np.array_equal(y.view(np.int32), np.maximum(x, 0).view(np.int32)):
        raise ValueError(f"Different raw FP32 values at n={n}")
print(f"{name} with apache-tvm-ffi {version('apache-tvm-ffi')}: 5 shapes, 4171 values")
"""


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def wheel(path, name):
    with zipfile.ZipFile(path) as archive:
        keys = archive.namelist()
        (meta,) = (k for k in keys if k.endswith(".dist-info/METADATA"))
        fields = BytesParser().parsebytes(archive.read(meta))
        deps = fields.get_all("Requires-Dist", [])
        check(
            any(d.startswith("apache-tvm-ffi") for d in deps),
            "Missing Apache dependency",
        )
        check(not any(d.startswith("tvm-ffi") for d in deps), "Unexpected distribution")
        loader = archive.read(name + "/_ops.py").decode()
        (lib,) = (p for p in keys if p.startswith(name + "/") and p.endswith(".so"))
        check(
            lib.count("/") == 1 and lib.split("/")[1] in loader, "Wrong extension path"
        )
        return deps


def run(source, binary, name, tmp, offline):
    package = name.replace("-", "_")
    project = tmp / name
    shutil.copytree(
        source / "examples" / "kernels" / name,
        project,
        ignore=shutil.ignore_patterns(
            "build",
            "dist",
            "__pycache__",
            "target",
            "*.so",
            "*.egg-info",
            "_ops.py",
            "_cmake_build",
        ),
    )
    env = dict(os.environ)
    env.update(
        HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        CARGO_NET_OFFLINE="true",
        CMAKE_ARGS="-DGPU_LANG=CPU",
        MAX_JOBS="2",
        CARGO_BUILD_JOBS="2",
        LDFLAGS="-Wl,--as-needed,--no-undefined",
    )
    for var in (
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "CARGO_TARGET_DIR",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        env.pop(var, None)
    if offline:
        env["UV_OFFLINE"] = "1"

    def call(*argv):
        subprocess.run(argv, cwd=project, env=env, check=True)

    call(binary, "create-pyproject", "--force", ".")
    config = tomllib.loads((project / "pyproject.toml").read_text())
    for key in (("build-system", "requires"), ("project", "dependencies")):
        deps = config[key[0]].get(key[1], [])
        check(
            EXPECTED in deps and "tvm-ffi" not in deps,
            f"Wrong {key} in generated project",
        )
    call("uv", "build", "--wheel", "--no-sources", "--python", sys.executable)
    (path,) = (project / "dist").glob("*.whl")
    print(name, wheel(path, package), flush=True)
    dest = tmp / (name + "-consumer")
    call("uv", "venv", "--python", sys.executable, dest)
    python = dest / "bin" / "python"
    call(
        "uv", "pip", "install", "--only-binary=:all:", "--python", python, path, "numpy"
    )
    call(python, "-IB", "-c", TEST, package)
    # An independent configuration supplies only the variable used by
    # find_package(Python); setup.py also sets Python3_EXECUTABLE.
    if name == "relu-rust":
        call(
            "cmake",
            "-B",
            "local-build",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGPU_LANG=CPU",
            "-DPython_EXECUTABLE=" + str(python),
        )
        call(
            "cmake",
            "--build",
            "local-build",
            "--target",
            "local_install",
            "--parallel",
            "2",
        )
        (record,) = (project / "build").glob("*/metadata.json")
        check(json.loads(record.read_text())["name"] == name, "Wrong package")
        check(len(list(record.parent.glob("*.so"))) == 1, "Missing shared library")
        check((record.parent / "_ops.py").is_file(), "Missing loader")
        print("local_install ok", record.parent.name, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("builder", type=Path)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    check(sys.platform == "linux", "This wheel check expects Linux")
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("relu-tvm-ffi", "relu-rust"):
            run(
                a.source.resolve(strict=True),
                a.builder.resolve(strict=True),
                name,
                Path(tmp),
                a.offline,
            )


if __name__ == "__main__":
    main()
