"""Verify the public, pinned TensorFold text-only weights and all large blobs.

The Hub uses a Git SHA-1 for small files and an LFS SHA-256 for large files.
The expected metadata digest covers every path, byte count and content hash.
"""

import argparse
import hashlib
import json
from pathlib import Path

MODEL = "ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4"
REVISION = "9a0539d8a6e768cd68056cb1481b3fd0986f508d"
DIGEST = "53d0f73c37ba9d7996077c8e02194cf0c685639544f2db7a8aea27a0d08e27ef"


def subset(k):
    return not (
        k.startswith(("assets/", "stats/", "index-slices/"))
        or k in (".gitattributes", "dense/vision-bf16.safetensors")
        or k.endswith(".py")
    )


def checked(manifest):
    got = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if got != DIGEST:
        raise ValueError("Changed model inventory")
    return manifest["files"]


def metadata():
    from huggingface_hub import HfApi

    info = HfApi(token=False).model_info(
        repo_id=MODEL, revision=REVISION, files_metadata=True
    )
    files = {
        x.rfilename: {"size": x.size, "sha": x.lfs.sha256 if x.lfs else x.blob_id}
        for x in info.siblings
        if subset(x.rfilename)
    }
    manifest = {"id": MODEL, "sha": info.sha, "files": files}
    checked(manifest)
    return manifest


def verify(p, f):
    if not p.is_file() or p.stat().st_size != f["size"]:
        return False
    with p.open("rb") as r:
        if len(f["sha"]) == 64:
            value = hashlib.file_digest(r, "sha256").hexdigest()
        else:
            value = hashlib.sha1(
                b"blob " + str(f["size"]).encode() + b"\0" + r.read()
            ).hexdigest()
    return value == f["sha"]


def scan(model, manifest):
    files = checked(manifest)
    paths = {
        p.relative_to(model).as_posix()
        for p in model.rglob("*")
        if (p.is_file() or p.is_symlink())
        and ".cache" not in p.relative_to(model).parts
    }
    if paths != set(files):
        raise ValueError("Extra or missing checkpoint files")
    for path, rec in files.items():
        if not verify(model / path, rec):
            raise ValueError("Different file " + path)
    return sum(rec["size"] for rec in files.values())


def get(model, path):
    from huggingface_hub import snapshot_download

    manifest = metadata()
    snapshot_download(
        MODEL,
        revision=REVISION,
        local_dir=model,
        allow_patterns=sorted(checked(manifest)),
        max_workers=4,
        token=False,
    )
    count = scan(model, manifest)
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return count


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dir", type=Path)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    size = (
        get(a.dir, a.manifest)
        if a.fetch
        else scan(a.dir, json.loads(a.manifest.read_text()))
    )
    print("Verified bytes", size)
