import unittest
from copy import deepcopy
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
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(0)
                vae = AutoencoderKLQwenImage(base_dim=32).eval().cuda().to(dtype=dtype)
                wrapped = kernel.kernelize_vae(vae)
                x = (torch.rand(1, 3, 1, 32, 40, device="cuda") * 2 - 1).to(dtype=vae.dtype)

                z = torch.randn(1, 16, 1, 4, 5, device="cuda").to(dtype=vae.dtype)
                expected_moments = vae.encode(x).latent_dist.parameters
                expected_image = vae.decode(z).sample
                reference = deepcopy(vae).float()
                matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
                cudnn_tf32 = torch.backends.cudnn.allow_tf32
                try:
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
                    reference_moments = reference.encode(x.float()).latent_dist.parameters
                    reference_image = reference.decode(z.float()).sample
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
                    torch.backends.cudnn.allow_tf32 = cudnn_tf32
                with patch.multiple(vae, encode=None, decode=None):
                    moments = wrapped.encode(x).latent_dist.parameters
                    image = wrapped.decode(z).sample
                # Empirical guard relative to the original model's dtype error.
                comparisons = (
                    ("encode", moments, expected_moments, reference_moments),
                    ("decode", image, expected_image, reference_image),
                )
                for operation, actual, expected, ref in comparisons:
                    with self.subTest(operation=operation):
                        self.assertEqual(actual.shape, expected.shape)
                        self.assertTrue(actual.isfinite().all())
                        self.assertGreater(actual.abs().max().item(), 0)
                        baseline = (expected.float() - ref).square().mean().sqrt().clamp_min(1e-7)
                        direct = (actual.float() - expected.float()).square().mean().sqrt()
                        reference_error = (actual.float() - ref).square().mean().sqrt()
                        self.assertLessEqual(direct.item(), 2 * baseline.item())
                        self.assertLessEqual(reference_error.item(), 1.5 * baseline.item())

                video = z.repeat(1, 1, 2, 1, 1)
                torch.testing.assert_close(wrapped.decode(video).sample, vae.decode(video).sample)


if __name__ == "__main__":
    unittest.main()
