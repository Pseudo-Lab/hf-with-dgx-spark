---
library_name: kernels
license: {{ license }}
tags:
  - qwen-image
  - triton
  - diffusers
---

# Qwen-Image VAE single-frame encoder and decoder

Use with the standard Diffusers 0.39.0 `AutoencoderKLQwenImage` on CUDA, in evaluation mode. Inputs must contain independent images with one temporal frame each. The model and inputs must share a device and dtype. Disable CUDA autocast, tiling and slicing.

```python
import torch
from kernels import get_kernel

kernel = get_kernel("{{ repo_id }}", version={{ version }})
with torch.inference_mode():
    posterior = kernel.encode_image(vae, pixels).latent_dist
    image = kernel.decode_image(vae, posterior.mode()).sample
```

This template assumes a trusted Hub build. For the local build use `get_local_kernel` as shown in the README. RGB pixels have shape `[B,3,1,H,W]` in `[-1,1]` with height and width divisible by 8. Raw latents have shape `[B,16,1,H/8,W/8]`.

BF16 and FP16 use spatial convolution where applicable. FP32 retains Diffusers arithmetic. All three paths omit temporal history. The functions are inference only and do not patch the model. Use the original VAE for video. See NOTICE for the modified vLLM-Omni helpers.
