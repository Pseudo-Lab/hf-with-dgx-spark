import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import AutoencoderKLQwenImage
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageUpsample
from kernels import get_local_kernel


class AdapterStateTest(unittest.TestCase):
    @torch.inference_mode()
    def test_flags_follow_original_and_enabled_flags_fallback(self):
        torch.manual_seed(0)
        vae = AutoencoderKLQwenImage(base_dim=32).eval()
        vae.enable_tiling(24, 24, 16, 16)
        vae.enable_slicing()
        kernel = get_local_kernel(Path(__file__).resolve().parents[1])

        class UpsampleOnly(kernel.VAEAdapter):
            replacements = {QwenImageUpsample: kernel.upsample_2x_forward}

            def supports(self, operation, tensor):
                return operation == "decode" and tensor.ndim == 5 and tensor.shape[2] == 1

        wrapped = kernel.kernelize_vae(vae, adapter=UpsampleOnly)
        z = torch.randn(2, 16, 1, 4, 5)
        wrapped.disable_tiling()
        wrapped.disable_slicing()
        expected = vae.decode(z).sample
        with patch.object(vae, 'decode', wraps=vae.decode) as original_decode:
            torch.testing.assert_close(wrapped.decode(z).sample, expected)
            original_decode.assert_not_called()
        self.assertFalse(wrapped._view.use_tiling)
        self.assertFalse(wrapped._view.use_slicing)
        for name in ('tiling', 'slicing'):
            getattr(vae, 'enable_' + name)()
            with patch.object(vae, 'decode', wraps=vae.decode) as original_decode, \
                 patch.object(vae, '_decode', wraps=vae._decode) as inner_decode:
                wrapped.decode(z)
                original_decode.assert_called_once()
                self.assertEqual(inner_decode.call_count, 2 if name == 'slicing' else 1)
            getattr(vae, 'disable_' + name)()
            torch.testing.assert_close(wrapped.decode(z).sample, expected)
            self.assertFalse(getattr(wrapped._view, 'use_' + name))


if __name__ == '__main__':
    unittest.main()
