# Qwen-Image VAE for independent images

This Hugging Face Kernels package provides two inference functions for the Diffusers 0.39.0 `AutoencoderKLQwenImage`. It leaves the model's methods, parameters and state dictionary intact. Wrap the VAE once with `kernel.kernelize_vae(vae)` to keep calling `encode`, `decode` and `forward`. The original instance still uses Diffusers.

**Use one temporal frame per example.** A batch can contain multiple independent images. A frame taken from an ongoing video can have the same shape but needs temporal context. Use the original VAE for video or streaming.

## Build and run

Run from the repository root with `kernel-builder` on PATH and a Python environment containing setuptools, CUDA PyTorch, Triton, Diffusers, Hugging Face Kernels and the dependencies needed to load the VAE. Tested with PyTorch 2.13.0+cu130, Triton 3.7.1, Diffusers 0.39.0 and Kernels 0.19.0 (GB10) or 0.19.1 (B200). The package includes its Triton helpers and does not require vLLM-Omni at runtime.

```bash
bash kernels/gb10-qwen-image-vae/build.sh
python -m unittest discover -s kernels/gb10-qwen-image-vae/tests -v
```

The example loads only the [VAE weights](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6/vae). Set `torch_dtype` to `torch.bfloat16` or `torch.float16`.

```python
from pathlib import Path

import torch
from diffusers import AutoencoderKLQwenImage
from kernels import get_local_kernel

vae = AutoencoderKLQwenImage.from_pretrained(
    "Qwen/Qwen-Image",
    subfolder="vae",
    revision="75e0b4be04f60ec59a75f475837eced720f823b6",
    torch_dtype=torch.bfloat16,
).to("cuda").eval()
kernel = get_local_kernel(Path("kernels/gb10-qwen-image-vae").resolve())

vae = kernel.kernelize_vae(vae)
pixels = torch.rand(1, 3, 1, 720, 1280, device=vae.device, dtype=vae.dtype) * 2 - 1
with torch.inference_mode():
    posterior = vae.encode(pixels).latent_dist
    image = vae.decode(posterior.mode()).sample
```

## Adapter behavior

The wrapper shares the VAE parameters. It uses the image kernels for eligible single-frame CUDA inference with gradients disabled. It delegates video, training, gradient-enabled calls, CUDA autocast, slicing, tiling and unsupported inputs to the original VAE. A single frame extracted from a video cannot be identified by shape. Keep the original VAE for streaming.

Wrap before compiling. Use `vae = kernel.unkernelize_vae(vae)` before saving or installing offload hooks. The wrapper changes the module type and adds an `original.` prefix to state dictionary keys. Wrapping twice with the same adapter and kernel returns the same wrapper.

## Replacing individual modules

The default Qwen-Image adapter runs the complete single-frame path. To reuse an existing VAE's decoder and replace only its 2× nearest-neighbor upsampling, pass a custom adapter to the original model.

```python
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageUpsample

class UpsampleOnly(kernel.VAEAdapter):
    replacements = {QwenImageUpsample: kernel.upsample_2x_forward}

    def supports(self, operation, tensor):
        return operation == "decode" and tensor.ndim == 5 and tensor.shape[2] == 1

original = kernel.unkernelize_vae(vae)
wrapped = kernel.kernelize_vae(original.eval(), adapter=UpsampleOnly)
with torch.inference_mode():
    image = wrapped.decode(posterior.mode()).sample
```

Keys match exact module types. Each replacement receives the module followed by its normal forward arguments. The adapter shallow-copies matching modules and their parents once, sharing parameters and buffers with the original. When tiling or slicing is enabled on the original or through the wrapper, calls use the original model. The replacement view refreshes both flags when it resumes. Rewrap after structural changes. Use this path for stateless inference layers. The original model retains its own methods. In this example the decoder keeps its temporal cache logic.

Use `supports(operation, tensor)` to restrict replacements to compatible inputs. For positional `forward(x, ...)`, allow `"forward"` only when every replacement is safe throughout the entire call. Otherwise the base adapter uses the original forward. For Diffusers-style VAEs with a posterior in `encode(...).latent_dist`, `kernel.KLAdapter` composes encode, posterior sampling or mode selection, and decode.

Only Qwen-Image has a built-in adapter. For a custom execution path, pass `kernel.kernelize_vae(vae, other_kernel, adapter=OtherAdapter)` and supply compatible `encode_image` or `decode_image` functions.

## Direct calls without the adapter

Pass the original VAE to these inference-only functions. They validate inputs directly and do not provide automatic fallback.

| Function | Input | Result |
|---|---|---|
| `encode_image(vae, pixels)` | RGB in `[-1, 1]`, shape `[B, 3, 1, H, W]` | `.latent_dist` with mean and log variance of shape `[B, 16, 1, H/8, W/8]` |
| `decode_image(vae, latents)` | Raw VAE latents of shape `[B, 16, 1, h, w]` | `.sample` in `[-1, 1]` of shape `[B, 3, 1, 8h, 8w]` |

Both functions accept `return_dict=False` for a single-element tuple. Use the raw latent representation expected by `vae.decode`. Undo any diffusion pipeline scaling or packing first.

- Use the standard Qwen-Image RGB checkpoint on one CUDA device. Keep the input and all weights on that device in the same dtype.
- Pixel height and width must be positive multiples of 8. The code has no resolution lookup table. Available memory and backend support still limit practical sizes.
- Use eval mode with CUDA autocast, slicing and tiling disabled. Both functions disable gradient recording. Training, offloading and custom processors are outside the tested configuration.
- Invalid frame counts raise `ValueError`. The functions cannot identify an isolated slice of a video.

## Computation and precision

For the first frame of a causal convolution with three temporal taps, the output is
`conv2d(0, W0) + conv2d(0, W1) + conv2d(x, W2) + bias`.
The first two contributions vanish. No later frame needs the intermediate features, so neither function stores temporal history.

- BF16 and FP16 use the current temporal slice for eligible convolutions, keep 3D convolution at layout-sensitive boundaries, and reuse channels-last normalization, residual addition and spatial upsampling helpers. Rounding can differ from Diffusers.
- For `torch.compile`, compile a function that calls the package and returns tensors. RMSNorm runs through a custom operator. Padding, residual addition and upsampling use the same Triton helpers and layout-dependent PyTorch fallbacks as eager execution.

See the [benchmark report](../../reports/qwen-image-vae-gb10/README.md) for the historical timing grid, the B200 recheck and numerical tests. [NOTICE](NOTICE) lists upstream sources.
