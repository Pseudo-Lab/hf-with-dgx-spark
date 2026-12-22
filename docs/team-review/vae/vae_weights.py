"""Obtain only the two VAE files from a public, fixed Qwen-Image revision."""

import argparse
import hashlib
from pathlib import Path

MODEL = "Qwen/Qwen-Image"
REV = "75e0b4be04f60ec59a75f475837eced720f823b6"
FILE = "vae/diffusion_pytorch_model.safetensors"
CONFIG = "vae/config.json"
SHA = "0c8bc8b758c649abef9ea407b95408389a3b2f610d0d10fcb054fe171d0a8344"
CFG = "91a8e175d85b57be6e0d8cdef1bec11e63836c57"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def verified(folder):
    body = (folder / CONFIG).read_bytes()
    need(
        len(body) == 730 and hashlib.sha1(b"blob 730\x00" + body).hexdigest() == CFG,
        "Invalid VAE configuration",
    )
    path = folder / FILE
    with path.open("rb") as f:
        need(
            path.stat().st_size == 253806966
            and hashlib.file_digest(f, "sha256").hexdigest() == SHA,
            "Invalid VAE weights",
        )
    return {"model": MODEL, "revision": REV, "weights": SHA, "config": CFG}


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder", type=Path)
    arg.add_argument("--local", action="store_true")
    a = arg.parse_args()
    if not a.local:
        from huggingface_hub import snapshot_download

        snapshot_download(
            MODEL,
            revision=REV,
            allow_patterns=[CONFIG, FILE],
            local_dir=a.folder,
            token=False,
        )
    print(verified(a.folder))
