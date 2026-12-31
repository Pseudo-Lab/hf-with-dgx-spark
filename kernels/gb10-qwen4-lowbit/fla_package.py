"""Fetch two public HF *kernel* snapshots for an isolated, offline FLA comparison."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path

PINS = {
    "fla": {
        "id": "kernels-community/fla",
        "revision": "8ece54e6ffeceb91ce2d1ceaaa007033c10562ae",
        "major": 3,
        "metadata": "5fefd60b2374a2fd66fee4b9d13bd32e1ba705b3961ec2442169bd48226aced1",
        "files": 333,
    },
    "einops": {
        "id": "kernels-community/einops",
        "revision": "bd3d771e5db40a9f478b21f4b2ac32a738796869",
        "major": 1,
        "metadata": "1dff41415c51d153b103d5f8889be152dff0817eaf2b8463e851b55799a7ea95",
        "files": 19,
    },
}


def fetch(root):
    from huggingface_hub import snapshot_download

    for name, repo in PINS.items():
        snapshot_download(
            repo["id"],
            repo_type="kernel",
            revision=repo["revision"],
            token=False,
            allow_patterns=["README.md", "build/torch-cuda/*"],
            max_workers=3,
            local_dir=root / name,
        )


def verify(root):
    for name, repo in PINS.items():
        path = root / name / "build" / "torch-cuda"
        data = (path / "metadata.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != repo["metadata"]:
            raise ValueError("Different upstream package metadata")
        meta = json.loads(data)
        digest = meta["digest"]
        files = digest["files"]
        if (
            meta["name"] != name
            or meta["version"] != repo["major"]
            or digest["algorithm"] != "sha256"
            or len(files) != repo["files"]
        ):
            raise ValueError("Unexpected build layout")
        actual = {
            f.relative_to(path).as_posix() for f in path.rglob("*") if f.is_file()
        }
        if actual != set(files) | {"metadata.json", "metadata.json.sigstore"}:
            raise ValueError("Use a clean snapshot and run Python with -B")
        for file, expected in files.items():
            got = base64.b64encode(
                hashlib.sha256((path / file).read_bytes()).digest()
            ).decode()
            if got != expected:
                raise ValueError("Changed pinned file " + file)


def configure(root):
    root = root.resolve()
    verify(root)
    if os.environ.get("HF_HUB_OFFLINE") != "1" or ":" in str(root):
        raise ValueError("Use an offline process with a simple local path")
    os.environ["LOCAL_KERNELS"] = ":".join(
        f"{p['id']}={root / name / 'build'}" for name, p in PINS.items()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    if a.fetch:
        fetch(a.folder)
    verify(a.folder)
    print("Verified pinned FLA and einops CUDA builds")
