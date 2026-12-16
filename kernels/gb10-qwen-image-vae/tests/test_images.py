import copy
import unittest
from pathlib import Path

import torch
from diffusers import AutoencoderKLQwenImage
from kernels import get_local_kernel


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class ImageVAETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = get_local_kernel(Path(__file__).resolve().parents[1])

    def setUp(self):
        torch.manual_seed(8513)
        self.vae = AutoencoderKLQwenImage(base_dim=32).eval().cuda()

    def test_single_frame_contract(self):
        for call, channels in ((self.kernel.encode_image, 3), (self.kernel.decode_image, 16)):
            for count in (0, 2, 5):
                with self.subTest(fn=call.__name__, frames=count), self.assertRaisesRegex(ValueError, "T=1"):
                    call(self.vae, torch.zeros(1, channels, count, 16, 16, device="cuda"))
        with self.assertRaisesRegex(ValueError, "multiples of 8"):
            self.kernel.encode_image(self.vae.half(), torch.zeros(1, 3, 1, 47, 72, device="cuda", dtype=torch.float16))

    def test_reject_fp32(self):
        for call, channels in ((self.kernel.encode_image, 3), (self.kernel.decode_image, 16)):
            with self.subTest(fn=call.__name__), self.assertRaisesRegex(ValueError, "BF16 or FP16"):
                call(self.vae, torch.zeros(1, channels, 1, 16, 16, device="cuda", dtype=torch.float32))

    @torch.inference_mode()
    def test_image_outputs_and_model_state(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                vae = copy.deepcopy(self.vae).to(dtype=dtype)
                x = torch.rand(2, 3, 1, 56, 104, dtype=dtype, device="cuda") * 2 - 1
                z = torch.randn(2, 16, 1, 7, 13, dtype=dtype, device="cuda")
                fp32 = self.vae.encode(x.float()).latent_dist
                fp32_image = self.vae.decode(z.float()).sample
                reference = vae.encode(x).latent_dist
                decoded = vae.decode(z).sample
                methods = vae.encode, vae.decode, vae.forward
                layouts = [(p.data_ptr(), p.stride()) for p in vae.parameters()]
                posterior = self.kernel.encode_image(vae, x).latent_dist
                image = self.kernel.decode_image(vae, z).sample
                self.assertEqual(methods, (vae.encode, vae.decode, vae.forward))
                self.assertEqual(layouts, [(p.data_ptr(), p.stride()) for p in vae.parameters()])
                for actual, expected, target in (
                    (posterior.mean, reference.mean, fp32.mean),
                    (posterior.logvar, reference.logvar, fp32.logvar),
                    (image, decoded, fp32_image),
                ):
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertEqual(actual.dtype, dtype)
                    self.assertTrue(torch.isfinite(actual).all())
                    # Compare each implementation to the same FP32 model on the same rounded input.
                    # The 25% margin on the reference RMSE is an empirical regression check.
                    baseline = (expected.float() - target).square().mean().sqrt()
                    error = (actual.float() - target).square().mean().sqrt()
                    self.assertLessEqual(error.item(), 1.25 * baseline.item())


if __name__ == "__main__":
    unittest.main()
