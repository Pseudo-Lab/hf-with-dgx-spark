"""Recreate the input and source identities of a GB10 Qwen-Image VAE replay."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from vae_weights import need

HERE = Path(__file__).resolve().parent
PEER = "a6cd9382c65ce1d24e5c6f3b8efb57243a02a078"
BLOBS = {
    "__init__.py": "0cf011ece2e6f766e107d05aea43d1ba9fa0ec08",
    "_adapter.py": "93f4844db2b2ffa62cb8f2b714f6d030723ba775",
    "_common.py": "811299c8ce1db1c803cd92ebecbe1e8638e76fa0",
    "_forwards.py": "f66e471ddce67e5dd8971b28608d8f035eebfc27",
    "_kernels.py": "c9b5a04e60f5e83bcfbfc1d26a7a3bb5c93b519f",
    "_qwen_image.py": "9f3c8af173f1cf5e1e2f56e9234f9e5147a28e1d",
}
OPS = "8005c4ef39105d8345e6df1180edabe5c98ea64595f9750c3663600a13f125cb"
VARIANT = "_qwen_image_vae_cuda_7246fb2d56"
# Batch, height, width
SIZES = ((2, 248, 424), (1, 720, 1280), (1, 1024, 1024))
TYPES = ("bfloat16", "float16")
ORDER = ("original", "wrapped", "wrapped", "original")
OPS_NAMES = ("encode", "decode")
REPS = 5


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(root):
    built = root / "build" / "torch-cuda"
    meta = json.loads((built / "metadata.json").read_bytes())
    need(
        meta["id"] == VARIANT and meta["digest"]["algorithm"] == "sha256",
        "Wrong kernel build",
    )
    files = meta["digest"]["files"]
    need(files.keys() == BLOBS.keys() | {"_ops.py"}, "Unexpected Python modules")
    for name, value in files.items():
        b = (built / name).read_bytes()
        need(hashlib.sha256(b).digest() == base64.b64decode(value), "Stale metadata")
        if name not in BLOBS:
            need(hashlib.sha256(b).hexdigest() == OPS, "Wrong generated glue")
        else:
            need(
                b == (root / "torch-ext" / "qwen_image_vae" / name).read_bytes()
                and hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
                == BLOBS[name],
                "Wrong source",
            )
    return {"commit": PEER, "id": VARIANT, "source": BLOBS, "generated": OPS}


def bits(x):
    import torch

    return hashlib.sha256(
        x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def inputs():
    import torch

    for batch, h, w in SIZES:
        seed = 8513 * 10**9 + batch * 10**7 + 4096 * h + w
        for dtype in TYPES:
            for op in OPS_NAMES:
                generator = torch.Generator(device="cpu").manual_seed(seed)
                if op == "encode":
                    x = (
                        torch.rand(
                            (batch, 3, 1, h, w),
                            generator=generator,
                            dtype=torch.float32,
                        )
                        * 2
                        - 1
                    )
                    shape = [batch, 32, 1, h // 8, w // 8]
                else:
                    x = torch.randn(
                        (batch, 16, 1, h // 8, w // 8),
                        generator=generator,
                        dtype=torch.float32,
                    )
                    shape = [batch, 3, 1, h, w]
                x = x.to(dtype=getattr(torch, dtype))
                yield (
                    {
                        "op": op,
                        "batch": batch,
                        "height": h,
                        "width": w,
                        "dtype": dtype,
                        "seed": seed,
                        "input": bits(x),
                        "output_shape": shape,
                    },
                    x,
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("package", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    print(package(args.package)["id"])
    import torch

    torch.set_num_threads(1)
    items = [v for v, _ in inputs()]
    dst = HERE / "inputs.json"
    if args.write:
        with dst.open("x") as f:
            f.write(json.dumps(items, indent=2, allow_nan=False) + "\n")
    need(json.loads(dst.read_bytes()) == items, "Different CPU inputs")
    need(not torch.cuda.is_initialized(), "CPU stage touched GPU")
    print("Verified input tensors", len(items))
