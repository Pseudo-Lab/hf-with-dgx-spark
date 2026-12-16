import unittest
from unittest.mock import patch

import torch
from diffusers import AutoencoderKLWan

from kernels import get_kernel

kernel = get_kernel("local/wan-vae-kernel", version=1)
enable, disable = kernel.enable, kernel.disable


class TestUnsupported(unittest.TestCase):
    def test_cpu_unchanged(self):
        model = AutoencoderKLWan(base_dim=16).eval()
        original = model._decode
        self.assertIs(enable(model), model)
        self.assertEqual(model._decode, original)
        self.assertIs(disable(model), model)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (12, 1)),
    "requires a B200 or GB10",
)
class TestSingleFrame(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8513)
        self.vae = AutoencoderKLWan(base_dim=32).eval().cuda()
        self.z = torch.randn(2, 16, 1, 7, 13, device="cuda")
        self.addCleanup(disable, self.vae)

    @torch.inference_mode()
    def test_decode_and_restore(self):
        vae, z = self.vae, self.z
        keys = tuple(vae.state_dict())
        original = vae._decode
        reference = vae.decode(z).sample
        self.assertIs(enable(vae), vae)
        handler = vae._decode
        self.assertIs(enable(vae)._decode, handler)
        self.assertEqual(tuple(vae.state_dict()), keys)
        with patch.object(vae.decoder, "forward", side_effect=AssertionError("unexpected fallback")):
            result = vae.decode(z).sample
            self.assertEqual(result.shape, (2, 3, 1, 56, 104))
            torch.testing.assert_close(result, reference, atol=1e-4, rtol=1e-4)
            pair = vae.decode(z, return_dict=False)
            self.assertIsInstance(pair, tuple)
            torch.testing.assert_close(pair[0], result, rtol=0, atol=0)
        self.assertIs(disable(vae), vae)
        self.assertEqual(vae._decode, original)
        torch.testing.assert_close(vae.decode(z).sample, reference, atol=0, rtol=0)

    @torch.inference_mode()
    def test_image_video_and_fallbacks(self):
        vae, z = self.vae, self.z
        video = torch.cat((z, -z), dim=2)
        reference = vae.decode(video).sample
        enable(vae)
        vae.decode(z)
        torch.testing.assert_close(vae.decode(video).sample, reference, rtol=0, atol=0)
        with patch.object(vae.decoder, "forward", wraps=vae.decoder.forward) as decoder:
            vae.decode(z.transpose(-1, -2))
            self.assertEqual(decoder.call_count, 1)
            vae.enable_slicing()
            vae.decode(z)
            self.assertEqual(decoder.call_count, 3)
            vae.disable_slicing()
            vae.enable_tiling()
            vae.decode(z)
            self.assertEqual(decoder.call_count, 4)

    def test_existing_override_is_preserved(self):
        def custom(z):
            return z

        self.vae._decode = custom
        self.assertIs(enable(self.vae)._decode, custom)
        self.assertIs(disable(self.vae)._decode, custom)

    @torch.inference_mode()
    def test_channels_last_upsample(self):
        enable(self.vae)
        upsample_nearest_2x = kernel._omni.upsample_nearest_2x

        x = torch.randn(2, 64, 7, 13, device="cuda").contiguous(memory_format=torch.channels_last)
        expected = torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest-exact")
        torch.testing.assert_close(upsample_nearest_2x(x), expected, rtol=0, atol=0)

    def test_gradients_and_training(self):
        vae, z = enable(self.vae), self.z.requires_grad_()
        vae.decode(z).sample.sum().backward()
        self.assertIsNotNone(z.grad)
        with torch.no_grad(), patch.object(vae.decoder, "forward", wraps=vae.decoder.forward) as decoder:
            vae.train().decode(z)
            self.assertTrue(decoder.called)

    @torch.inference_mode()
    def test_weights_are_live(self):
        vae = enable(self.vae)
        first = vae.decode(self.z).sample
        vae.decoder.conv_out.weight.zero_()
        updated = vae.decode(self.z).sample
        self.assertFalse(torch.equal(first, updated))
        torch.testing.assert_close(updated, disable(vae).decode(self.z).sample, rtol=0, atol=0)

    @torch.inference_mode()
    def test_fullgraph(self):
        vae = enable(self.vae)
        expected = vae.decode(self.z).sample
        compiled = torch.compile(vae.decode, fullgraph=True, dynamic=False,
                                 options={"emulate_precision_casts": True, "layout_optimization": False})
        torch.testing.assert_close(compiled(self.z).sample, expected, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
