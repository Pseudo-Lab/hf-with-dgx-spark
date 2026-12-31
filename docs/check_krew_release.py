"""Preview KREW's main and v1 files offline, without a token or an uploader.

This checks the four current flat packages. A preview adds the license files
that kernel-builder 0.19.1 does not send. It cannot certify the build sandbox,
confirm permission to publish, or establish redistribution rights.
"""

import argparse
import hashlib
import json
from pathlib import Path

import check_hf_snapshot as snap

# The reviewed Apache-2.0 text in all four kernel directories.
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"


def exact_files(root, allowed):
    """Reject anything the recursive builder could send outside the snapshot."""
    paths = set()
    for path in root.rglob("*"):
        snap.require(not path.is_symlink(), f"Linked artifact: {path}")
        if not path.is_dir():
            paths.add(path.relative_to(root).as_posix())
    snap.require(
        paths == allowed, f"Review files under {root}: {sorted(paths ^ allowed)}"
    )


def preview(source, revision):
    folders = (
        source.parent,
        source,
        source / "build",
        source / "build" / snap.VARIANT,
        source / "build/benchmarks",
        source / "benchmarks",
        source / "torch-ext",
        source / "torch-ext" / source.name.replace("-", "_"),
    )
    for path in folders:
        snap.require(
            path.is_dir() and not path.is_symlink(), f"Check directory: {path}"
        )
    repo, commit, files = snap.package(source)
    snap.require(commit == revision, f"Rebuild {repo} from {revision}, found {commit}")
    expected = {k.removeprefix("build/") for k in files if k.startswith("build/")}
    exact_files(source / "build", expected | {"CARD.md", "benchmarks/benchmark.py"})
    exact_files(source / "benchmarks", {"benchmark.py"})
    card = files["README.md"]
    header = card.decode().split("---", 2)
    snap.require(
        len(header) == 3
        and not header[0].strip()
        and {"library_name: kernels", "license: apache-2.0"}
        <= set(header[1].splitlines())
        and b"{{" not in card,
        f"Check card metadata and template: {repo}",
    )
    license_text = snap.read(source / "LICENSE")
    snap.require(
        hashlib.sha256(license_text).hexdigest() == LICENSE_SHA256,
        f"Review LICENSE for {repo}",
    )
    extra = {"LICENSE": license_text}
    notice = source / "NOTICE"
    if notice.exists() or notice.is_symlink():
        extra["NOTICE"] = snap.read(notice)
    return repo, {"main": {"README.md": card, **extra}, "v1": {**files, **extra}}


def inventory(files):
    # Bind both names and contents. This is a comparison aid, not a signature.
    digests = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    encoded = json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()
    return {
        "files": len(files),
        "bytes": sum(map(len, files.values())),
        "inventory_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def plan(packages, revision, names, stage=None):
    # Check all requested candidates before writing anything. Never update an
    # existing directory or include unrelated files from the checkout.
    repos = dict(preview(packages / name, revision) for name in names)
    if stage is not None:
        stage.mkdir(mode=0o700, exist_ok=False)
        for repo, refs in repos.items():
            for branch, contents in refs.items():
                for key, data in contents.items():
                    path = stage / repo / branch / key
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as stream:
                        stream.write(data)
    return {
        "kind": "offline-preview",
        "source_commit": revision,
        "builder_commit": snap.BUILDER,
        "repositories": {
            repo: {ref: inventory(data) for ref, data in refs.items()}
            for repo, refs in repos.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, default=snap.PACKAGES)
    parser.add_argument(
        "--revision", required=True, help="Expected full source Git SHA"
    )
    parser.add_argument("--kernel", choices=snap.NAMES, help="Check just this package")
    parser.add_argument(
        "--stage", type=Path, help="Optional new local preview directory"
    )
    args = parser.parse_args()
    targets = [args.kernel] if args.kernel else snap.NAMES
    print(json.dumps(plan(args.packages, args.revision, targets, args.stage), indent=2))
