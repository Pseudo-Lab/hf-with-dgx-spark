import copy
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_adapter(self):
        vae = self.vae.bfloat16()
        wrapped = self.kernel.kernelize_vae(vae)
        self.assertIs(self.kernel.kernelize_vae(wrapped), wrapped)
        self.assertIs(self.kernel.unkernelize_vae(wrapped), vae)
        self.assertIs(wrapped.config, vae.config)
        self.assertIs(next(wrapped.parameters()), next(vae.parameters()))
        x = torch.randn(1, 3, 1, 32, 40, device="cuda", dtype=vae.dtype)
        with torch.inference_mode():
            posterior = self.kernel.encode_image(vae, x).latent_dist
            expected = self.kernel.decode_image(vae, posterior.mode()).sample
            with patch.object(vae, "encode", side_effect=AssertionError), patch.object(
                vae, "decode", side_effect=AssertionError
            ):
                torch.testing.assert_close(wrapped(x, return_dict=False)[0], expected)
                generator = torch.Generator(device="cuda")
                z = posterior.sample(generator=generator.manual_seed(42))
                sampled = self.kernel.decode_image(vae, z).sample
                actual = wrapped(x, sample_posterior=True, generator=generator.manual_seed(42))
                torch.testing.assert_close(actual.sample, sampled)

    @torch.inference_mode()
    def test_adapter_flags(self):
        wrapped = self.kernel.kernelize_vae(self.vae.bfloat16())
        x = torch.randn(1, 3, 1, 32, 40, device="cuda", dtype=self.vae.dtype)
        for flag in ("use_tiling", "use_slicing"):
            with self.subTest(flag=flag), patch.object(self.vae, "encode") as encode:
                setattr(wrapped, flag, True)
                self.assertTrue(getattr(self.vae, flag))
                self.assertIs(wrapped.encode(x), encode.return_value)
                setattr(self.vae, flag, False)
                self.assertFalse(getattr(wrapped, flag))

    @torch.inference_mode()
    def test_custom_adapter(self):
        class OtherAdapter(self.kernel.VAEAdapter):
            def supports(self, operation, tensor):
                return operation == "encode"

        class OtherKernel:
            @staticmethod
            def encode_image(model, x, return_dict=True):
                return model(x) + 1

        model = torch.nn.Identity().eval()
        with self.assertRaises(TypeError):
            self.kernel.kernelize_vae(model, adapter=OtherAdapter)
        with self.assertRaises(TypeError):
            self.kernel.kernelize_vae(model, OtherKernel)
        wrapped = self.kernel.kernelize_vae(model, OtherKernel, adapter=OtherAdapter)
        x = torch.tensor([2.0])
        torch.testing.assert_close(wrapped.encode(x), x + 1)
        self.assertIs(self.kernel.kernelize_vae(wrapped), wrapped)
        with self.assertRaises(ValueError):
            self.kernel.kernelize_vae(wrapped, object())

    def test_selective_replacement(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.block = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU())

            def encode(self, x, return_dict=True):
                return self.block(x)

            def decode(self, x, return_dict=True):
                return self.block(x)

            def forward(self, x):
                return self.encode(x)

        def shifted(layer, x):
            return torch.nn.functional.linear(x, layer.weight, layer.bias) + 1

        class Adapter(self.kernel.VAEAdapter):
            replacements = {torch.nn.Linear: shifted}

            def supports(self, operation, tensor):
                return operation != "decode" and tensor.ndim == 2

        model = Model().cuda().eval()
        x = torch.randn(2, 4, device="cuda")
        original = model(x)
        expected = (model.block[0](x) + 1).relu()
        wrapped = self.kernel.kernelize_vae(model, adapter=Adapter)
        self.assertEqual(len(wrapped.state_dict()), len(model.state_dict()))
        torch.testing.assert_close(wrapped(x), original)
        with torch.inference_mode():
            torch.testing.assert_close(wrapped.encode(x), expected)
            torch.testing.assert_close(wrapped.decode(x), original)
            torch.testing.assert_close(wrapped(x[None]), original[None])
            torch.testing.assert_close(torch.compile(wrapped, fullgraph=True)(x), expected)
            torch.testing.assert_close(model(x), original)
            model.block[0].weight.zero_()
            torch.testing.assert_close(wrapped.encode(x), (model.block[0](x) + 1).relu())
            wrapped.use_tiling = True
            torch.testing.assert_close(wrapped.encode(x), model.encode(x))
        self.assertIs(self.kernel.unkernelize_vae(wrapped), model)

    @torch.inference_mode()
    def test_upsample_only(self):
        from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageUpsample

        class Adapter(self.kernel.VAEAdapter):
            replacements = {QwenImageUpsample: self.kernel.upsample_2x_forward}

            def supports(self, operation, tensor):
                return operation == "decode" and tensor.shape[2] == 1

        vae = self.vae.bfloat16()
        z = torch.randn(1, 16, 1, 4, 5, device="cuda", dtype=vae.dtype)
        expected = vae.decode(z).sample
        wrapped = self.kernel.kernelize_vae(vae, adapter=Adapter)
        with patch.object(QwenImageUpsample, "forward", side_effect=AssertionError):
            torch.testing.assert_close(wrapped.decode(z).sample, expected, rtol=0, atol=0)
        torch.testing.assert_close(vae.decode(z).sample, expected, rtol=0, atol=0)

    def test_adapter_copy(self):
        wrapped = self.kernel.kernelize_vae(self.vae)
        cloned = copy.deepcopy(wrapped)
        self.assertIs(cloned.kernel, wrapped.kernel)
        self.assertIsNot(cloned.original, self.vae)
        self.assertNotEqual(next(cloned.parameters()).data_ptr(), next(wrapped.parameters()).data_ptr())
        cloned.use_slicing = True
        self.assertFalse(wrapped.use_slicing)

    @torch.inference_mode()
    def test_fullgraph(self):
        vae = self.kernel.kernelize_vae(copy.deepcopy(self.vae).bfloat16())
        pixels = torch.randn(1, 3, 1, 56, 104, device="cuda", dtype=vae.dtype)
        latents = torch.randn(1, 16, 1, 7, 13, device="cuda", dtype=vae.dtype)

        def run(x, z):
            return vae.encode(x).latent_dist.parameters, vae.decode(z).sample

        reference = (
            self.vae.encode(pixels.float()).latent_dist.parameters,
            self.vae.decode(latents.float()).sample,
        )
        baseline = (
            vae.original.encode(pixels).latent_dist.parameters,
            vae.original.decode(latents).sample,
        )
        actual = torch.compile(run, fullgraph=True, dynamic=False)(pixels, latents)
        for output, eager, target in zip(actual, baseline, reference):
            self.assertEqual(output.shape, eager.shape)
            self.assertEqual(output.dtype, eager.dtype)
            self.assertTrue(torch.isfinite(output).all())
            self.assert_reference_error(output, eager, target)

    def assert_reference_error(self, actual, expected, target):
        # Compare each implementation to the same FP32 model on the same rounded input.
        # The 25% margin on the reference RMSE is an empirical regression check.
        baseline = (expected.float() - target).square().mean().sqrt()
        error = (actual.float() - target).square().mean().sqrt()
        self.assertLessEqual(error.item(), 1.25 * baseline.item())

    def test_adapter_fallback(self):
        vae = self.vae.bfloat16()
        wrapped = self.kernel.kernelize_vae(vae)
        x = torch.randn(1, 3, 1, 32, 40, device="cuda", dtype=vae.dtype)
        self.assertTrue(wrapped.encode(x).latent_dist.mean.requires_grad)
        with torch.inference_mode(), patch.object(vae, "encode") as encode:
            for flag in ("training", "use_tiling", "use_slicing"):
                with patch.object(vae, flag, True):
                    self.assertIs(wrapped.encode(x), encode.return_value)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self.assertIs(wrapped.encode(x), encode.return_value)
        with torch.inference_mode():
            z = torch.randn(1, 16, 2, 4, 5, device="cuda", dtype=vae.dtype)
            torch.testing.assert_close(wrapped.decode(z).sample, vae.decode(z).sample)
            vae.float()
            torch.testing.assert_close(wrapped(x.float()).sample, vae(x.float()).sample)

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
                    self.assert_reference_error(actual, expected, target)


if __name__ == "__main__":
    unittest.main()
