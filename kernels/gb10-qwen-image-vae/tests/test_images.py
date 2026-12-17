import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import AutoencoderKLQwenImage
from kernels import get_local_kernel


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class ImageVAETest(unittest.TestCase):
    @torch.inference_mode()
    def test_image_roundtrip(self):
        kernel = get_local_kernel(Path(__file__).resolve().parents[1])
        vae = AutoencoderKLQwenImage(base_dim=32).eval().cuda().bfloat16()
        wrapped = kernel.kernelize_vae(vae)
        x = torch.randn(1, 3, 1, 32, 40, device="cuda", dtype=vae.dtype)

        with patch.multiple(vae, encode=None, decode=None):
            z = wrapped.encode(x).latent_dist.mode()
            image = wrapped.decode(z).sample
        self.assertEqual(image.shape, x.shape)
        self.assertTrue(image.isfinite().all())

        video = z.repeat(1, 1, 2, 1, 1)
        torch.testing.assert_close(wrapped.decode(video).sample, vae.decode(video).sample)


if __name__ == "__main__":
    unittest.main()
