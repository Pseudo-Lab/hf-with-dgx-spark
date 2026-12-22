"""Fetch pinned AArch64 kernel builds into a dedicated cache, or verify them.

Ordinary offline use never changes the Hub cache. Fetch uses a fresh cache and
records immutable commit snapshots under the version aliases used by Transformers.
"""

import argparse
import hashlib
import json
from pathlib import Path

BUNDLES = {
    "Atlas-Inference/gdn": (
        "7f064fcd95d78738918f1f52894699e6566249c3",
        None,
        "torch212-cxx11-cu130-aarch64-linux",
    ),
    "kernels-community/fla": (
        "14c59d36abbf3a0762d10ea79f0d796bbfc436e2",
        "v3",
        "torch-cuda",
    ),
    "kernels-community/activation": (
        "ac1456bb9b6a4afaafda9e7813162f9a6b8fd762",
        "v2",
        "torch-stable-abi210-cu130-aarch64-linux",
    ),
    "kernels-community/einops": (
        "67e5a843493541a978112ba53c8fb53f331949b3",
        "v1",
        "torch-cuda",
    ),
    "kernels-community/liger-kernels": (
        "fe4e1ad7906166844d13b4a3c628f11caa0c2eeb",
        "v4",
        "torch-cuda",
    ),
    "kernels-community/mamba-ssm": (
        "d09bf9f3939df60dbe914f34c0201f42852c8c04",
        "v7",
        "torch212-cu130-aarch64-linux",
    ),
    "kernels-community/rotary": (
        "98489101bc4e52735ec8112dc3ef12199086b320",
        "v2",
        "torch212-cu130-aarch64-linux",
    ),
}
MANIFEST = Path(__file__).with_name("builds.json")


def require(flag, message):
    if not flag:
        raise ValueError(message)


def file_hash(path, remote):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    n = path.stat().st_size
    if remote is not None:
        require(remote.size == n, f"Unexpected file size: {remote.path}")
        if remote.lfs is not None:
            require(remote.lfs.sha256 == digest, f"Changed LFS object: {remote.path}")
        else:
            blob = hashlib.sha1(f"blob {n}\0".encode() + path.read_bytes()).hexdigest()
            require(blob == remote.blob_id, f"Changed Git object: {remote.path}")
    return [n, digest]


def index(cache, api=None):
    inventory = {}
    for repo, (rev, alias, variant) in BUNDLES.items():
        dest = cache / ("kernels--" + repo.replace("/", "--"))
        if alias:
            require(
                (dest / "refs" / alias).read_text().strip() == rev,
                f"Wrong version alias for {repo}",
            )
        snapshot = dest / "snapshots" / rev
        scope = "build/" + variant
        local = {
            p.relative_to(snapshot).as_posix(): p
            for p in (snapshot / scope).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }
        require(scope + "/metadata.json" in local, f"Missing {repo}")
        entries = {}
        if api is not None:
            entries = {
                e.path: e
                for e in api.list_repo_tree(
                    repo,
                    path_in_repo=scope,
                    recursive=True,
                    revision=rev,
                    repo_type="kernel",
                )
                if hasattr(e, "blob_id")
            }
            require(local.keys() == entries.keys(), f"Different build files for {repo}")
        files = {k: file_hash(local[k], entries.get(k)) for k in sorted(local)}
        digest = hashlib.sha256(
            json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        inventory[repo] = {
            "commit": rev,
            "alias": alias,
            "variant": variant,
            "files": len(files),
            "bytes": sum(v[0] for v in files.values()),
            "sha256": digest,
        }
    return inventory


def verify(cache):
    registry = json.loads(MANIFEST.read_bytes())
    require(index(cache) == registry, "Kernel build inventory mismatch")
    return hashlib.sha256(MANIFEST.read_bytes()).hexdigest()


def fetch(cache):
    from huggingface_hub import snapshot_download

    cache.mkdir(exist_ok=False, parents=True)
    for repo, (rev, alias, variant) in BUNDLES.items():
        path = Path(
            snapshot_download(
                repo,
                repo_type="kernel",
                revision=rev,
                cache_dir=cache,
                allow_patterns=[f"build/{variant}/*"],
                token=False,
                max_workers=2,
            )
        )
        require(path.name == rev, "Unexpected snapshot")
        if alias:
            # Restrict aliases to this newly created, offline test cache.
            refs = path.parent.parent / "refs"
            refs.mkdir(exist_ok=True)
            with (refs / alias).open("x") as out:
                out.write(rev)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "cache", type=Path, help="Use $HF_HOME/hub, the Hub cache directory"
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true")
    mode.add_argument(
        "--remote",
        action="store_true",
        help="Also compare every file with the pinned public Hub index",
    )
    a = cli.parse_args()
    if a.fetch:
        fetch(a.cache)
    if a.remote or a.fetch:
        from huggingface_hub import HfApi

        require(
            index(a.cache, HfApi(token=False)) == json.loads(MANIFEST.read_bytes()),
            "Unexpected Hub artifact",
        )
    print(verify(a.cache))
