"""Trace deterministic VAE encode/decode combinations on numeric RGB inputs.

This is a reconstruction diagnostic. No pipeline, timing or image export.
"""

import argparse
import copy
import json
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from diffusers import AutoencoderKLQwenImage
from identity import bits, digest, package
from photo_inputs import ROOT, ROUTES, SOURCES, TYPES, images, require, sha
from vae_weights import verified

from kernels import get_local_kernel


def difference(reference, result):
    require(
        reference.dtype == result.dtype == np.uint8
        and reference.shape == result.shape
        and result.ndim == 3
        and result.shape[2] == 3,
        "RGB comparison",
    )
    delta = np.abs(result.astype(np.int16) - reference.astype(np.int16))
    channel = np.bincount(delta.ravel(), minlength=256)
    pixel = np.bincount(np.max(delta, axis=2).ravel(), minlength=256)
    return {"channels": channel.tolist(), "pixels": pixel.tolist()}


def quantize(y):
    u = y[0, :, 0].permute(1, 2, 0).contiguous().cpu().double()
    return torch.round((u.clamp(-1, 1) + 1) * 127.5).to(torch.uint8).numpy()


def call(raw, wrapped, mode, op, x):
    # Reject a silent fallback on this particular input, including the repeat.
    def run(m):
        if op == "encode":
            return m.encode(x).latent_dist.mode().contiguous()
        return m.decode(x).sample.contiguous()

    if mode == "D":
        y = run(raw)
    else:
        with patch.object(raw, op, side_effect=AssertionError("silent fallback")):
            y = run(wrapped)
    require(y.dtype == x.dtype and torch.isfinite(y).all().item(), "Invalid output")
    return y


def pass_once(raw, wrapped, x):
    latent = {k: call(raw, wrapped, k, "encode", x) for k in "DK"}
    require(
        all(
            z.shape == (1, 16, 1, x.shape[-2] // 8, x.shape[-1] // 8)
            for z in latent.values()
        ),
        "Latent shape",
    )
    before = {k: bits(v) for k, v in latent.items()}
    decoded = {
        route: call(raw, wrapped, route[1], "decode", latent[route[0]])
        for route in ROUTES
    }
    require(all(y.shape == x.shape for y in decoded.values()), "Reconstruction size")
    require(before == {k: bits(v) for k, v in latent.items()}, "Mutated latent")
    return before, decoded


@torch.inference_mode()
def compare(raw, wrapped, rgb, dtype):
    x = (
        torch.from_numpy(rgb.copy())
        .permute(2, 0, 1)
        .contiguous()[None, :, None]
        .float()
    )
    x = (x / 127.5 - 1.0).to(dtype=getattr(torch, dtype), device=raw.device)
    start = bits(x)
    latent, y = pass_once(raw, wrapped, x)
    repeats, again = pass_once(raw, wrapped, x)
    stamps = {k: bits(v) for k, v in y.items()}
    checks = {k: bits(v) for k, v in again.items()}
    require(
        latent == repeats and stamps == checks and bits(x) == start,
        "Changed input or repeated output",
    )
    clipped = {k: quantize(v) for k, v in y.items()}
    return {
        "dtype": dtype,
        "input": start,
        "latent": [latent, repeats],
        "outputs": [stamps, checks],
        "rgb": {k: sha(a.tobytes()) for k, a in clipped.items()},
        "source": {k: difference(rgb, v) for k, v in clipped.items()},
        "baseline": {k: difference(clipped["DD"], clipped[k]) for k in ROUTES[1:]},
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("package", "weights", "inputs", "out"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    require(__debug__ and not a.out.exists(), "Use fresh output")
    torch.set_num_threads(1)
    torch.manual_seed(8513)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    samples = list(images(a.inputs))
    expected = json.loads((ROOT / "photos.json").read_bytes())
    require([entry for entry, _ in samples] == expected, "Different input bytes")
    data = {
        "package": package(a.package),
        "model": verified(a.weights),
        "gpu": torch.cuda.get_device_name(0),
        "sm": list(torch.cuda.get_device_capability(0)),
        "versions": {
            k: version(k)
            for k in ("torch", "kernels", "diffusers", "triton", "pillow", "numpy")
        },
        "sources": {k: digest(ROOT / k) for k in SOURCES},
        "tf32": torch.backends.cudnn.allow_tf32
        or torch.backends.cuda.matmul.allow_tf32,
        "results": [],
    }
    require(data["sm"] == [12, 1], "Expected GB10")
    kernel = get_local_kernel(a.package.resolve())
    cpu = AutoencoderKLQwenImage.from_pretrained(
        a.weights / "vae",
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    ).eval()
    require(len(cpu.state_dict()) == 194, "Wrong checkpoint")
    for t in TYPES:
        raw = copy.deepcopy(cpu).to(device="cuda", dtype=getattr(torch, t))
        wrapped = kernel.kernelize_vae(raw)
        require(kernel.unkernelize_vae(wrapped) is raw, "Wrong control")
        for entry, rgb in samples:
            row = compare(raw, wrapped, rgb, t)
            row["image"] = entry
            data["results"].append(row)
            print(entry["file"], t, row["baseline"]["KK"]["pixels"][0], flush=True)
        del raw, wrapped
    with a.out.open("x") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
