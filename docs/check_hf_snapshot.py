"""Stage four reviewed, local kernel-builder packages in a private, offline cache.

No download, login, repository creation or upload. The cache revision comes
from local build provenance and is not an actual Hub commit. Run once per
process with Python -IB. Pass --model to run the complete card example.
"""

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import tempfile
import tomllib
from pathlib import Path

PACKAGES = Path(__file__).resolve().parents[1] / "kernels"
NAMES = {
    "gb10-rmsnorm-gated": "rms_norm_gated_gb10",
    "gb10-qwen4-attention": "decode_attention",
    "gb10-binary-draft": "prepare_binary_draft",
    "gb10-qwen4-lowbit": "load_lossless",
}
ORG = "huggingface-KREW"
BUILDER = "a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f"
VARIANT = "torch-cuda"


def require(valid, message):
    if not valid:
        raise ValueError(message)


def read(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or linked file {path}")
    return path.read_bytes()


def package(source):
    name = source.name
    require(name in NAMES, f"Unknown package {name}")
    cfg = tomllib.loads(read(source / "build.toml").decode())
    general = cfg["general"]
    repo = general["hub"]["repo-id"]
    require(
        repo == f"{ORG}/{name}" and general["name"] == name and general["version"] == 1,
        "Different repository or interface",
    )
    build = source / "build"
    variant = build / VARIANT
    metadata = read(variant / "metadata.json")
    meta = json.loads(metadata)
    provenance = meta["provenance"]
    for kind in ("kernel", "kernel-builder"):
        info = provenance[kind]
        require(
            info["dirty"] is False and re.fullmatch("[0-9a-f]{40}", info["commit"]),
            "Dirty or unknown build",
        )
    backend = {"type": "cuda"}
    if name != "gb10-rmsnorm-gated":
        backend["archs"] = ["12.1"]
    require(
        provenance["kernel-builder"]["commit"] == BUILDER
        and meta["name"] == name
        and meta["version"] == 1
        and meta["build-layout"] == "files"
        and meta["backend"] == backend
        and meta["license"] == general["license"] == "Apache-2.0",
        "Unexpected variant",
    )
    # Only include the flat Python/PTX sources used by these four packages
    # and the two generated files. Never stage a populated build/ recursively.
    src = source / "torch-ext" / name.replace("-", "_")
    originals = {p.name for p in src.iterdir() if p.suffix in (".py", ".ptx")}
    expected = originals | {"_ops.py", "symbols.json"}
    files = meta["digest"]["files"]
    require(
        "__init__.py" in originals
        and meta["digest"]["algorithm"] == "sha256"
        and set(files) == expected,
        "Unexpected file digest list",
    )
    actual = {p.name for p in variant.iterdir() if p.name != "__pycache__"}
    require(actual == expected | {"metadata.json"}, "Stale or missing build files")
    contents = {"build/torch-cuda/metadata.json": metadata}
    for filename in sorted(expected):
        data = read(variant / filename)
        digest = base64.b64encode(hashlib.sha256(data).digest()).decode()
        require(digest == files[filename], f"Digest mismatch for {name}/{filename}")
        if filename in originals:
            require(data == read(src / filename), f"Rebuild {name}/{filename}")
        contents[f"build/torch-cuda/{filename}"] = data
    card = read(build / "CARD.md")
    text = read(source / "CARD.md").decode()
    rendered = text.replace("{{ repo_id }}", repo).replace("{{ version }}", "1")
    require(card.rstrip() == rendered.encode().rstrip(), f"Rebuild {name} card")
    contents["README.md"] = card
    benchmark = "benchmarks/benchmark.py"
    contents[benchmark] = read(source / benchmark)
    require(contents[benchmark] == read(build / benchmark), f"Rebuild {name} benchmark")
    return repo, provenance["kernel"]["commit"], contents


def stage(sources, cache):
    staged = {}
    revision = None
    for name in NAMES:
        repo, commit, contents = package(sources / name)
        if revision is None:
            revision = commit
        require(commit == revision, "Packages are from different commits")
        repo_path = cache / ("kernels--" + repo.replace("/", "--"))
        snapshot = repo_path / "snapshots" / commit
        (repo_path / "refs").mkdir(parents=True)
        (repo_path / "refs" / "v1").write_text(commit)
        for filename, data in contents.items():
            path = snapshot / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        staged[name] = repo, snapshot, len(contents)
    return staged


def execute(staged, model):
    import torch
    from kernels import get_kernel

    require(torch.cuda.get_device_name() == "NVIDIA GB10", "Expected GB10")
    loaded = {}
    for name, (repo, snapshot, count) in staged.items():
        by_version = get_kernel(repo, version=1, trust_remote_code=[repo])
        by_revision = get_kernel(repo, revision=snapshot.name, trust_remote_code=[repo])
        for module in (by_version, by_revision):
            require(
                Path(module.__file__).resolve()
                == snapshot / "build" / VARIANT / "__init__.py"
                and callable(getattr(module, NAMES[name], None)),
                f"Unexpected module for {repo}",
            )
        loaded[name] = by_revision
        print(f"{repo} v1, {snapshot.name[:7]}, {count} files, {NAMES[name]} OK")
    if model is not None:
        sys.path.insert(0, str(PACKAGES / "gb10-qwen4-lowbit"))
        import verify_example

        ids, scores = verify_example.run_with(model, loaded.__getitem__)
        require(
            verify_example.fingerprints(ids, scores) == verify_example.EXPECTED,
            "Card example changed",
        )
        print(f"{len(ids)} IDs and {scores.numel()} raw FP32 logits match")
    return loaded


def offline(tmp, cache):
    # Set these before importing either Hub or kernels. Never use the caller's cache.
    for key in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "LOCAL_KERNELS",
        "UNSTABLE_KERNELS_ALL_LATEST",
    ):
        os.environ.pop(key, None)
    os.environ.update(
        HF_HOME=tmp,
        HF_HUB_CACHE=str(cache),
        KERNELS_CACHE=str(cache),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, default=PACKAGES)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--model", type=Path, help="Local Qwen4-35B-A3B checkpoint")
    action.add_argument(
        "--files-only", action="store_true", help="No Torch or GPU required"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp).resolve() / "hub"
        staged = stage(args.packages, cache)
        print(
            f"{len(staged)} local snapshots, {sum(n for _, _, n in staged.values())} files"
        )
        if args.files_only:
            return
        offline(tmp, cache)
        execute(staged, args.model)


if __name__ == "__main__":
    main()
