"""CPU regression for the partial replacement in PR #4. No pretrained weights."""

import argparse
import sys
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import torch
from diffusers import AutoencoderKLQwenImage
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageUpsample


@torch.inference_mode()
def run(root):
    sys.path.insert(0, str(root / "kernels/gb10-qwen-image-vae/torch-ext"))
    import qwen_image_vae as kernel

    class UpsampleOnly(kernel.VAEAdapter):
        replacements: ClassVar[dict] = {QwenImageUpsample: kernel.upsample_2x_forward}

        def supports(self, operation, tensor):
            return operation == "decode" and tensor.ndim == 5 and tensor.shape[2] == 1

    torch.set_num_threads(1)
    torch.manual_seed(42)
    original = AutoencoderKLQwenImage(base_dim=32).eval()
    latent = torch.randn(1, 16, 1, 4, 5)
    original.enable_tiling(24, 24, 16, 16)
    wrapped = kernel.kernelize_vae(original, adapter=UpsampleOnly)
    wrapped.disable_tiling()
    if original.use_tiling or wrapped.use_tiling:
        raise ValueError("Requested flag did not reach the model")
    gold = original.decode(latent).sample.clone()
    view = wrapped._view
    with patch.object(view, "tiled_decode", wraps=view.tiled_decode) as tiled:
        actual = wrapped.decode(latent).sample.clone()
    changed = (gold != actual).sum().item()
    print(
        "tiled calls",
        tiled.call_count,
        "max_abs",
        (gold - actual).abs().max().item(),
        "different",
        changed,
        "of",
        gold.numel(),
    )
    # Isolate stale flags without modifying either source tree.
    view.use_tiling = original.use_tiling
    view.use_slicing = original.use_slicing
    restored = wrapped.decode(latent).sample
    torch.testing.assert_close(gold, restored, rtol=0, atol=0)
    print("same after flag synchronization", torch.equal(gold, restored))
    if tiled.call_count or changed:
        raise ValueError("Partial replacement still uses the old tiling policy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    run(parser.parse_args().checkout.resolve(strict=True))
