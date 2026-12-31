"""Verify the three scikit-image reference files. No model or CUDA required."""

import argparse
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVISION = "e8a42ba85aaf5fd9322ef9ca51bc21063b22fcae"
# Public files. Attribution and the pinned scikit-image registry are in README.md.
FILES = {
    "chelsea.png": {
        "sha256": "596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb",
        "blob": "fae212d2befa8926f05d7cf06c799f06b81545ab",
        "width": 451,
        "height": 300,
    },
    "coffee.png": {
        "sha256": "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7",
        "blob": "f8350bf7e6e22734667f8c86fd230a741370fbcb",
        "width": 600,
        "height": 400,
    },
    "rocket.jpg": {
        "sha256": "c2dd0de7c538df8d111e479619b129464d0269d0ae5fd18ca91d33a7fdfea95c",
        "blob": "32bdd33960c60d012fc71b5fd80a7ccc24d3b906",
        "width": 640,
        "height": 427,
    },
}
TYPES = ("bfloat16", "float16")
ROUTES = ("DD", "DK", "KD", "KK")
SOURCES = (
    "identity.py",
    "vae_weights.py",
    "photo_inputs.py",
    "photo_model.py",
    "photos.json",
)


def require(flag, label):
    if not flag:
        raise ValueError(label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_bytes(name, folder, fetch):
    metadata = FILES[name]
    path = folder / name
    if fetch and not path.exists():
        from urllib.request import urlopen

        url = f"https://raw.githubusercontent.com/scikit-image/scikit-image/{REVISION}/skimage/data/{name}"
        with urlopen(url, timeout=25) as response:
            data = response.read(1024 * 1024)
        require(sha(data) == metadata["sha256"], f"Unexpected download for {name}")
        folder.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as out:
            out.write(data)
    data = path.read_bytes()
    require(sha(data) == metadata["sha256"], f"Unexpected file for {name}")
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    require(blob == metadata["blob"], "Different git content")
    return data


def images(folder, fetch=False):
    from importlib.metadata import version

    import numpy as np
    from PIL import Image, features

    for name, meta in FILES.items():
        data = source_bytes(name, folder, fetch)
        with Image.open(io.BytesIO(data)) as pic:
            w, h = pic.size
            require(
                w == meta["width"] and h == meta["height"] and pic.mode == "RGB",
                f"Wrong RGB source for {name}",
            )
            values = np.asarray(pic)
        # Restrict the numeric evaluation to complete 8x8 blocks. No resampling.
        H, W = h // 8 * 8, w // 8 * 8
        rgb = np.ascontiguousarray(values[:H, :W, :])
        require(
            rgb.dtype == np.uint8 and rgb.shape == (H, W, 3),
            "RGB numeric representation",
        )
        yield (
            {
                "file": name,
                "height": H,
                "width": W,
                "revision": REVISION,
                "file_sha256": sha(data),
                "rgb_sha256": sha(rgb.tobytes()),
                "pillow": version("pillow"),
                "jpeg": features.version("libjpeg_turbo"),
            },
            rgb,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--record", type=Path)
    args = cli.parse_args()
    items = [row for row, _ in images(args.folder, args.fetch)]
    if args.record:
        with args.record.open("x") as out:
            json.dump(items, out, indent=2)
            out.write("\n")
    else:
        require(
            items == json.loads((ROOT / "photos.json").read_bytes()),
            "Different RGB input or JPEG/Pillow version",
        )
    print("Verified scikit-image inputs", len(items))
