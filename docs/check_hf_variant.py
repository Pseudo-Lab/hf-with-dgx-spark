"""Check SDK names with the real builder and a small, local Nix flake.

The build outputs are Nix text files with the canonical directory names.
Look up the shell attributes with nix eval without entering a development
shell. No upload commands, external flake inputs or model weights are used.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_hf_interrupt as cli
from check_hf_snapshot import require
from check_hf_upload import sources

PATCH = HERE / "kernel-builder-variant.diff"
SCOPE = {"build": "redistributable", "devshell": "devShells", "testshell": "testShells"}
FLAKE = """{
  outputs = { self }:
    let
      lib = {
        inherit (builtins) replaceStrings;
        versions.majorMinor = v: v;
      };
      sdkOf = version: system: cuda:
        import ./sdk.nix {
          inherit lib;
          python = { inherit version; abi = "abi3"; };
          useBackend = cuda;
          buildConfig = { inherit system; backend = "cuda"; cudaVersion = "13.0"; };
        };
      names = import ./names.nix { inherit lib; };
      all = [
        (sdkOf "3.12" "aarch64-linux" true)
        (sdkOf "3.12" "x86_64-linux" false)
        (sdkOf "3.13" "aarch64-linux" false)
        (names.mkNames "torch-cuda" "torch214-cu130-aarch64-linux")
        (names.mkNames "sdk" "sdk")
      ];
      table = field: builtins.listToAttrs (map (n: { name = n.${field}; value = builtins.toFile "variant" n.variant; }) all);
    in {
      variants = map (n: n.attrName) all;
      archVariants = map (n: n.archAttrName) all;
      canonical = map (n: n.variant) all;
      redistributable = table "attrName";
      devShells = table "archAttrName";
      testShells = table "archAttrName";
    };
}"""
# For a shell, record the exact command-line target and resolve the real
# attribute. Keep --version, show-config, eval and build on the original Nix.
PROBE = r"""#!/bin/sh
set -eu
case "$1" in
    build|develop)
        printf '%s\n' "$1" "$2" >> "$TRACE"
        if [ "$1" = develop ]; then
            record=$("$REAL_NIX" eval --offline --raw "$2")
            cat "$record" > "$RESULT"
            exit 0
        fi
        ;;
esac
exec "$REAL_NIX" "$@"
"""

SDK = (
    "sdk-cuda-13.0-cpython-3.12-abi3-aarch64-linux",
    "sdk-cpython-3.12-abi3-x86_64-linux",
    "sdk-cpython-3.13-abi3-aarch64-linux",
)
MIXED = (
    SDK[0].replace("13.0", "13_0"),
    SDK[0].replace("3.12", "3_12"),
)
BAD = (
    SDK[0].replace("3.12", "3.11"),
    SDK[0].replace("13.0", "12.8"),
    SDK[0].replace("3.12", "3..12"),
    SDK[1].replace("x86_64", "x86.64"),
    "sdk.missing",
)


def matrix(shell, patched):
    current = "torch214-cu130-aarch64-linux" if shell else "torch-cuda"
    wrong = "torch-cuda" if shell else "torch214-cu130-aarch64-linux"
    for name in SDK:
        yield name.replace(".", "_"), name
    yield current, "torch-cuda"
    yield "sdk", "sdk"
    for name in SDK:
        yield name, name if patched else None
    for name in MIXED:
        yield name, SDK[0] if patched else None
    for name in (*BAD, wrong):
        yield name, None


def run(binary, tree, env, folder, patched):
    folder.mkdir()
    versions = tree / "nix-builder/lib/variants"
    for name in ("sdk.nix", "names.nix"):
        shutil.copyfile(versions / name, folder / name)
    (folder / "flake.nix").write_text(FLAKE)
    probe = folder / "nix"
    probe.write_text(PROBE)
    probe.chmod(0o700)
    nix = shutil.which("nix", path=env["PATH"])
    require(nix is not None, "Expected Nix with flakes enabled")
    trace = folder / "trace"
    result = folder / "result"
    shell_result = folder / "shell-output"
    env = dict(
        env,
        REAL_NIX=nix,
        TRACE=str(trace),
        RESULT=str(shell_result),
        PATH=str(folder) + os.pathsep + env["PATH"],
    )

    def call(*args):
        return subprocess.run(
            [binary, *args],
            env=env,
            cwd=folder,
            capture_output=True,
            text=True,
            timeout=50,
            check=False,
        )

    selected = rejected = 0
    for command, scope in SCOPE.items():
        shell = command != "build"
        names = call("list-variants", *(["--arch"] if shell else []))
        cases = list(matrix(shell, patched))
        require(names.returncode == 0, names.stderr)
        require(
            names.stdout.splitlines() == [key for key, _ in cases[:5]],
            "Changed name list",
        )
        for name, canonical in cases:
            for path in (trace, result, shell_result):
                path.unlink(missing_ok=True)
            out = call(command, "--variant", name)
            if canonical is None:
                require(
                    out.returncode != 0
                    and f"Unknown variant `{name}`" in out.stderr
                    and not trace.exists(),
                    f"Expected pre-build rejection of {name}",
                )
                rejected += 1
            else:
                require(out.returncode == 0, out.stderr)
                target = name.replace(".", "_")
                require(
                    trace.read_text().splitlines()
                    == ["develop" if shell else "build", f"{folder}#{scope}.{target}"],
                    "Unexpected Nix target",
                )
                path = shell_result if shell else result
                require(path.read_text() == canonical, "Wrong marker name")
                selected += 1
    print(
        "patched" if patched else "stock",
        selected,
        "selected",
        rejected,
        "rejected",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for patched, tree, env in sources(args.archive, root, PATCH, cli.REVISION):
            binary = cli.build(tree, env, root)
            run(binary, tree, env, root / ("after" if patched else "before"), patched)


if __name__ == "__main__":
    main()
