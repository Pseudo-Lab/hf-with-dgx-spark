"""Fetch the pinned public checkpoint and check all 15 files before benchmarking."""

import argparse
import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).with_name("checkpoint.json")
MODEL = "7ac669b8fb476ba926491e3d1c39f9330d68dbed"
NAME = "autotrust/AutoTrust-Decider-Mini-9B"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(folder, files):
    total = 0
    for name, entry in files.items():
        path = folder / name
        n = path.stat().st_size
        total += n
        require(n == entry["size"], name)
        with path.open("rb") as f:
            if entry["algorithm"] == "sha256":
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            else:
                require(entry["algorithm"] == "git-blob", name)
                digest = hashlib.sha1(f"blob {n}\0".encode() + f.read()).hexdigest()
        require(entry["digest"] == digest, f"Unexpected bytes in {name}")
        print(name, n, digest, flush=True)
    return total


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument(
        "--local", action="store_true", help="Only verify files already present"
    )
    a = cli.parse_args()
    metadata = json.loads(MANIFEST.read_bytes())
    files = metadata["files"]
    require(
        metadata["model"] == NAME
        and metadata["revision"] == MODEL
        and len(files) == 15,
        "Changed checkpoint manifest",
    )
    if not a.local:
        from huggingface_hub import snapshot_download

        snapshot_download(
            NAME,
            revision=MODEL,
            allow_patterns=list(files),
            token=False,
            local_dir=a.folder,
            max_workers=2,
        )
    print("verified model", MODEL, verify(a.folder, files))
