"""Reproduce Kernel Builder's upload *path list* on four local packages.

Use a reviewed Hugging Face source archive and cached Cargo dependencies.
All mutations and generated Python bytecode stay in a temporary directory.
No Hub calls, credentials or access to the user's original build cache.
"""

import argparse
import hashlib
import io
import json
import os
import py_compile
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from check_hf_snapshot import BUILDER, NAMES, PACKAGES, VARIANT, require, stage

ARCHIVES = {
    "37484743ffe6da8c2174859a192b64404a280045ca4f3864c35a68ca60d439bd": BUILDER,
    "7a8a5d7ca5fc2aca36ef42ccbddeb5e0bba55efb5a4940f1624e9d72365415c0": "668d09cb75f62ddd58ee01199b2d058562ac8bd1",
}
PATCH = Path(__file__).resolve().with_name("kernel-builder-bytecode.diff")


def matrix(packages, temp):
    staged = stage(packages, temp / "cache")
    cases = {}
    for name, (_, root, count) in staged.items():
        variant = root / "build" / VARIANT
        expected = json.loads((variant / "metadata.json").read_bytes())["digest"][
            "files"
        ]
        clean = sorted(
            "build/" + VARIANT + "/" + k for k in [*expected, "metadata.json"]
        )
        require(len(clean) == count - 2, "Unexpected snapshot layout")
        # Compile without running any of the package's code.
        py = sorted(variant.glob("*.py"))
        for path in py:
            py_compile.compile(str(path), doraise=True)
        raw = sorted(
            p.relative_to(root).as_posix() for p in variant.rglob("*") if p.is_file()
        )
        require(len(raw) == len(clean) + len(py), "Unexpected bytecode layout")
        require(set(clean).issubset(raw), "Build file changed")
        cases[name] = (root.relative_to(temp).as_posix(), raw, clean)
        print(name, len(raw), "->", len(clean), flush=True)
    require(set(cases) == set(NAMES), "Incomplete package list")
    return cases


def fixture(cases, patched):
    code = """
    #[test]
    fn test_local_packages() {
        let work = Path::new(env!("KREW_TEST_DIR"));
"""
    for path, raw, clean in cases.values():
        code += f"""
        {{
            let build = work.join({json.dumps(path)}).join("build");
            let mut ops = vec![];
            collect_build_commit_ops(&build, &[build.join("torch-cuda")], &BTreeSet::new(), &mut ops).unwrap();
            let paths: Vec<_> = ops.iter().filter_map(|op| match op {{
                CommitOperation::Add {{ path_in_repo, .. }} => Some(path_in_repo.as_str()),
                _ => None,
            }}).collect();
            assert_eq!(paths, {json.dumps(clean if patched else raw)});
        }}
"""
    return code + "    }\n"


def sources(archive, temp, patch, revision):
    """Yield the original and patched source with offline Cargo settings."""
    content = archive.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    require(digest in ARCHIVES, "Use a reviewed, pinned source archive")
    if revision is not None:
        require(ARCHIVES[digest] == revision, "Different Kernel Builder revision")
    with tarfile.open(mode="r:gz", fileobj=io.BytesIO(content)) as tar:
        tar.extractall(path=temp, filter="data")
    source = temp / ("kernels-" + ARCHIVES[digest])
    print("Testing", source.name, flush=True)
    env = os.environ.copy()
    for k in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
    ):
        env.pop(k, None)
    env.update(
        KREW_TEST_DIR=str(temp),
        HF_HOME=str(temp / "home"),
        HF_HUB_OFFLINE="1",
        GIT_CEILING_DIRECTORIES=str(temp),
        CARGO_NET_OFFLINE="true",
    )
    for patched in (False, True):
        if patched:
            subprocess.run(
                ["git", "apply", "--check", patch], cwd=source, env=env, check=True
            )
            subprocess.run(["git", "apply", patch], cwd=source, env=env, check=True)
        yield patched, source, env


def run(archive, cases, temp, *, patch=PATCH, make_fixture=fixture, revision=None):
    for patched, source, env in sources(archive, temp, patch, revision):
        upload = source / "kernel-builder/src/upload.rs"
        original = upload.read_text()
        marker = "mod tests {\n    use super::*;"
        require(original.count(marker) == 1, "Missing test module")
        upload.write_text(
            original.replace(marker, marker + "\n" + make_fixture(cases, patched))
        )
        proc = subprocess.run(
            [
                "cargo",
                "test",
                "--offline",
                "--locked",
                "-p",
                "hf-kernel-builder",
                "--bin",
                "kernel-builder",
                "upload::tests::test_local_packages",
                "--",
                "--exact",
            ],
            cwd=source,
            env=env,
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        require("1 passed; 0 failed" in proc.stdout, "Missing test result")
        print("Patched" if patched else "Original", "paths match", flush=True)
        upload.write_text(original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Reviewed .tar.gz of a supported HF revision"
    )
    parser.add_argument("--packages", type=Path, default=PACKAGES)
    args = parser.parse_args()
    require(sys.pycache_prefix is None, "Use python3 -BES without pycache redirection")
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d).resolve()
        run(args.archive, matrix(args.packages, folder), folder)
