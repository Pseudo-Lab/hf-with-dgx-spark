"""Recreate the local benchmark runners from seven files in a clean upstream tree."""

import argparse
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from check_hf_focus import SOURCE
from hf_cli_suite import check

HERE = Path(__file__).resolve().parent
CLI = "kernels/src/kernels/_internals/cli/"
RUNNER = CLI + "benchmark.py"
FILES = (
    "docs/source/cli-benchmark.md",
    "kernels/src/kernels/_internals/benchmark.py",
    CLI + "__init__.py",
    RUNNER,
    CLI + "benchmark_jobs.py",
    "kernels/tests/test_cli_benchmark.py",
    "kernels/tests/test_cli_benchmark_jobs.py",
)
DIGESTS = {
    "plain": "55a2b446e2f3a948a5552f65b4f87f6d97a89e065e7a9353f45aad7409085b59",
    "exact": "f43be02b0aa23278fdadca215c169c5f58f4a0f5f5ef52fdfe7ff0eea4693afe",
    "focus": "145c6f3d82b2d7ae172bb7f02c219a868b0994230f67977d4c2dbf579d8111dc",
    "bits": "43869c30d75fb00a1fd63c75b9632f92a3ede6b6b75d7c96ed7e5bb139a8f6ab",
    "time": "1274dab5aad3dd5a6bf2c2ffe144badb99d8656d6e5b0c46884340a694e505dd",
    "paired": "fbd0a11a948ed338939bb362c352c5d6c3b2eec495769f88c8aae99eaa50384f",
    "focused": "21d05cf99e2e6037e42994931ae4ef4b579ccb97b937e463638f3a5b361080da",
    "strict": "1082724dc9faa29c5f5866ea9f7c7686dbff995b8ce01027eb926e2973541dd3",
}
PATCHES = {
    "tuple": "9e6060c6f7cf6c29bf8cd4267a58198d4eefd8abad1b59ba0a6e0a0c0f5712f5",
    "tuple-exact": "a3b60ab0eb59c11a2e26eacb40177fc46cb9ec3ae958cdef89ebeae384cf1c29",
    "clock": "19bad6470089591ced601e68f25ae6069f9c82f1d7427e8fec280c6bda074433",
    "bitwise": "a2e8d5ff1c0a08fba59414d9f6f6de0bdb6aaba2e2733f564f9b7a7800b58973",
    "focus": "00833e574ca481a0a2ebf51e7b7cc2156e063a2a364cba295af06e63a1cc15d8",
}


def git(cwd, *args):
    return subprocess.check_output(["git", *args], cwd=cwd)


def fingerprint(tree):
    # Hash the test cases and explanations in addition to the executable code.
    h = sha256()
    for name in FILES:
        h.update(name.encode("ascii") + b"\0")
        h.update(sha256((tree / name).read_bytes()).digest())
    return h.hexdigest()


def patch(tree, name):
    file = HERE / f"benchmark-{name}.diff"
    check(sha256(file.read_bytes()).hexdigest() == PATCHES[name], "Different patch")
    git(tree, "apply", "--check", str(file))
    git(tree, "apply", str(file))


def audit(source):
    # Read committed sources only. No checkout, index changes or upstream builds.
    with TemporaryDirectory() as folder:
        work = Path(folder)
        base = work / "base"
        for name in FILES:
            p = base / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(git(source, "show", SOURCE + ":" + name))

        def copy(target, parent="base"):
            return Path(shutil.copytree(work / parent, work / target))

        patch(copy("time"), "clock")
        patch(copy("paired", "time"), "bitwise")
        patch(copy("selector"), "focus")
        union = copy("focused", "selector")
        # Both flags add adjacent keyword arguments. Preserve the selector
        # edits first. The fingerprints below bind the exact merge result.
        for name in FILES:
            if (base / name).read_bytes() != (work / "time" / name).read_bytes():
                body = git(
                    work,
                    "merge-file",
                    "--union",
                    "-p",
                    str(union / name),
                    str(base / name),
                    str(work / "time" / name),
                )
                (union / name).write_bytes(body)
        patch(copy("strict", "focused"), "bitwise")
        patch(copy("plain"), "tuple")
        patch(copy("focus", "selector"), "tuple")
        patch(copy("exact"), "bitwise")
        patch(work / "exact", "tuple-exact")
        patch(copy("bits", "selector"), "bitwise")
        patch(work / "bits", "tuple-exact")
        for name, digest in DIGESTS.items():
            tree = work / name
            check(fingerprint(tree) == digest, "Different files in " + name)
            print(name, sha256((tree / RUNNER).read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source",
        type=Path,
        help="Local clone of huggingface/kernels containing " + SOURCE,
    )
    audit(p.parse_args().source.resolve(strict=True))


if __name__ == "__main__":
    main()
