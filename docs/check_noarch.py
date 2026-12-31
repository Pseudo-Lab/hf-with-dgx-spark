"""Check both architecture fields in edition 6 without a GPU or Hub access."""

import argparse
import subprocess
import tempfile
from pathlib import Path

TOML = """\
[general]
name = "gb10-binary-draft"
version = 1
edition = 6
license = "Apache-2.0"
backends = ["{backend}"]

[general.hub]
repo-id = "huggingface-KREW/gb10-binary-draft"

[torch-noarch]
pyext = ["py", "pyi", "ptx"]
"""


def cases(aliases):
    for backend, canonical, value in (
        ("cuda", "cuda_capabilities", "12.1"),
        ("rocm", "rocm_archs", "gfx942"),
    ):
        alias = canonical.replace("_", "-")
        yield backend, value, [canonical], ""
        yield backend, value, [alias], "" if aliases else "Unknown field " + alias
        if backend == "cuda":
            yield backend, value, ["cuda-capabilites"], "Unknown field cuda-capabilites"
        for keys in ([canonical, alias], [alias, canonical]):
            error = (
                "Duplicate field " + canonical if aliases else "Unknown field " + alias
            )
            yield backend, value, keys, error


def check(builder, aliases):
    subprocess.run([builder, "--version"], check=True)
    with tempfile.TemporaryDirectory() as folder:
        for backend, value, fields, expected in cases(aliases):
            options = "".join(f'{name} = ["{value}"]\n' for name in fields)
            (Path(folder) / "build.toml").write_text(
                TOML.format(backend=backend) + options, encoding="utf-8"
            )
            result = subprocess.run(
                [builder, "check-config", folder],
                check=False,
                capture_output=True,
                text=True,
            )
            message = (result.stdout + result.stderr).splitlines()
            if expected:
                ok = result.returncode > 0 and any(
                    s.strip().split(". Expected")[0] == expected for s in message
                )
            else:
                ok = result.returncode == 0
            if not ok:
                raise RuntimeError(f"{fields} expected {expected or 'OK'}\n{message}")
            print(" + ".join(fields), "->", expected or "OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("builder", nargs="?", default="kernel-builder")
    p.add_argument("--expect-aliases", action="store_true")
    a = p.parse_args()
    check(a.builder, a.expect_aliases)
