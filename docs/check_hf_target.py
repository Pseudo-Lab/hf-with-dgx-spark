"""Exercise the proposed kernels download preflight using local files or one pinned public build.

Use the patched client on PYTHONPATH. A local transport implements the Hub calls
for four verified torch-cuda filesets. The CLI, the Python entry point, the Rust
lock and metadata parsers and the dependency resolution remain real.
"""

import argparse
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import check_hf_snapshot as snapshot
from check_hf_snapshot import require

BUILD = "build/torch-cuda"
METADATA = BUILD + "/metadata.json"
TARGETS = (None, "12.1", "12.0", "9.0", "13.0")
FALLBACK = snapshot.ORG + "/gb10-rmsnorm-gated"


class LocalTransport:
    """Record requests at the metadata and snapshot boundaries."""

    def __init__(self, sources):
        self.sources = sources
        self.listed = []
        self.headers = []
        self.payloads = []
        self.header_bytes = 0
        self.body_bytes = 0

    def source(self, repo, repo_type, revision):
        src = self.sources[repo]
        require(repo_type == "kernel" and revision == src.name, "Unpinned request")
        return src

    def list_repo_tree(self, repo, *, path_in_repo, repo_type, revision):
        from huggingface_hub.hf_api import RepoFolder

        self.source(repo, repo_type, revision)
        require(path_in_repo == "build", "Wrong tree")
        self.listed.append(repo)
        return [RepoFolder(path=BUILD, oid="1" * 40)]

    def hf_hub_download(self, repo, *, filename, repo_type, revision, **kw):
        root = self.source(repo, repo_type, revision)
        require(filename == METADATA, "Unexpected file request")
        self.headers.append(repo)
        self.header_bytes += (root / filename).stat().st_size
        return str(root / filename)

    def snapshot_download(self, repo, *, allow_patterns, repo_type, revision, **kw):
        root = self.source(repo, repo_type, revision)
        require(allow_patterns == [BUILD + "/*"], "Unexpected variant")
        require(
            repo in self.headers and repo not in self.payloads, "Unexpected snapshot"
        )
        self.payloads.append(repo)
        self.body_bytes += sum(
            p.stat().st_size
            for p in (root / BUILD).iterdir()
            if p.name != "metadata.json"
        )
        return str(root)


def accepted(repo, target):
    return repo == FALLBACK or target in (None, "12.1")


def python_trial(api, target):
    import kernels

    for repo, src in api.sources.items():
        ok = accepted(repo, target)
        kwargs = {} if target is None else {"cuda_capability": target}
        try:
            out = kernels.install_kernel(
                repo, revision=src.name, trust_remote_code=[repo], **kwargs
            )
        except ValueError as exc:
            require(
                not ok and f"CUDA capability {target}" in str(exc),
                "Unexpected rejection",
            )
        else:
            require(ok and out == src / BUILD, "Unexpected install")
    return [repo for repo in api.sources if accepted(repo, target)]


def cli_trial(api, target, directory):
    from kernels._internals.cli import main
    from kernels._rust import KernelDependency, KernelLock, KernelLocks, KernelVersion

    entries = {
        KernelDependency(repo_id=repo, version=KernelVersion.Version(1)): KernelLock(
            src.name
        )
        for repo, src in api.sources.items()
    }
    (directory / "kernels.lock").write_text(KernelLocks(entries).to_json())
    args = ["kernels", "download", str(directory)]
    if target is not None:
        args.extend(["--cuda-capability", target])
    ok = all(accepted(repo, target) for repo in api.sources)
    log = io.StringIO()
    with contextlib.redirect_stderr(log), patch.object(sys, "argv", args):
        try:
            main()
        except SystemExit as exc:
            require(
                not ok
                and exc.code == 1
                and f"CUDA capability {target}" in log.getvalue(),
                "Unexpected command failure",
            )
        else:
            require(ok, "Command missed a mismatch")
    return list(api.sources) if ok else []


def run(packages):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        snapshot.offline(tmp, root / "cache")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        staged = snapshot.stage(packages, root / "sources")
        sources = {repo: src for repo, src, _ in staged.values()}
        import torch

        import kernels

        require(
            not torch.cuda.is_available() and torch.version.cuda,
            "Use a CUDA build of torch without a visible GPU",
        )
        print(kernels.__version__, next(iter(sources.values())).name)
        print("entry,target,metadata_requests,metadata_bytes,snapshots,payload_bytes")
        for entry in ("python", "cli"):
            for target in TARGETS:
                api = LocalTransport(sources)
                path = "install" if entry == "python" else "cli.download"
                with (
                    patch(f"kernels._internals.{path}._get_hf_api", return_value=api),
                    patch.object(
                        torch.cuda, "get_device_capability", side_effect=AssertionError
                    ),
                ):
                    expected = (
                        python_trial(api, target)
                        if entry == "python"
                        else cli_trial(api, target, root)
                    )
                require(
                    api.headers == api.listed
                    and len(set(api.listed)) == len(api.listed)
                    and api.headers
                    and sorted(expected) == sorted(api.payloads)
                    and (not expected or set(api.headers) == set(sources)),
                    "Unexpected transfer plan",
                )
                print(
                    entry,
                    target or "default",
                    len(api.headers),
                    api.header_bytes,
                    len(api.payloads),
                    api.body_bytes,
                    sep=",",
                )


def public_trial(tmp):
    """Opt-in real Hub read. Keep all files in one new disposable cache."""
    import base64
    import hashlib
    import json

    repo = "kernels-community/relu"
    commit = "00cd73396b10c19697b541e59af1dfcdae72bb71"
    variant = "torch214-cu130-aarch64-linux"
    cache = Path(tmp) / "hub"
    snapshot.offline(tmp, cache)
    os.environ.update(HF_HUB_OFFLINE="0", CUDA_VISIBLE_DEVICES="")
    import kernels

    path = (
        cache
        / "kernels--kernels-community--relu"
        / "snapshots"
        / commit
        / "build"
        / variant
    )

    def install(capability):
        return kernels.install_kernel(repo, revision=commit, cuda_capability=capability)

    try:
        install("7.0")
    except ValueError as exc:
        require("CUDA capability 7.0" in str(exc), "Unexpected refusal")
    else:
        raise ValueError("Unsupported target accepted")
    require(
        path.exists() and sorted(p.name for p in path.iterdir()) == ["metadata.json"],
        "Expected a metadata-only snapshot with this Torch and ABI",
    )
    meta = path / "metadata.json"
    before = meta.read_bytes()
    print(kernels.__version__, repo, commit, variant)
    print("7.0", 1, len(before))
    require(
        install("12.1") == path and meta.read_bytes() == before,
        "Unexpected revision or metadata",
    )
    manifest = json.loads(before)["digest"]
    require(manifest["algorithm"] == "sha256", "Unexpected digest algorithm")
    actual = {
        p.relative_to(path).as_posix(): p.read_bytes()
        for p in path.rglob("*")
        if p.is_file()
    }
    require(
        set(actual)
        == set(manifest["files"]) | {"metadata.json", "metadata.json.sigstore"},
        "Unexpected payload",
    )
    for name, expected in manifest["files"].items():
        require(
            hashlib.sha256(actual[name]).digest()
            == base64.b64decode(expected, validate=True),
            "Unexpected digest",
        )
    print("12.1", len(actual), sum(map(len, actual.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, default=snapshot.PACKAGES)
    parser.add_argument(
        "--public",
        action="store_true",
        help="Read published kernels-community/relu files from the Hub without importing them",
    )
    args = parser.parse_args()
    if args.public:
        with tempfile.TemporaryDirectory() as tmp:
            public_trial(tmp)
    else:
        run(args.packages)
