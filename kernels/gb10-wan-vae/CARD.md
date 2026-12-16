---
library_name: kernels
license: {{ license }}
tags:
  - wan
  - triton
  - diffusers
---

# Wan2.1 single-frame VAE decoder

Enable on an existing Diffusers `AutoencoderKLWan` once, before compilation. The model keeps its public `decode` method and state dictionary.

```python
import torch
from kernels import get_kernel

kernel = get_kernel("{{ repo_id }}", version={{ version }})
kernel.enable(vae)
with torch.inference_mode():
    image = vae.decode(latents).sample
kernel.disable(vae)
```

This example requires a configured local override or a published, trusted repository. Use `get_local_kernel(path)` with a downloaded build.

The CUDA fast path supports contiguous `[B, 16, 1, h, w]` latents in FP16, BF16 or FP32 on GB10 and B200. Output size is `8h × 8w`. The model must be in evaluation mode with gradients and CUDA autocast off. For multiple frames, slicing or tiling, the plugin keeps the existing decode path. Rounding can differ from the original decoder.

Requires the host's Diffusers 0.39 Wan2.1 model, PyTorch and Triton. The implementation uses modified vLLM-Omni kernels for spatial upsampling and residual addition. See NOTICE for attribution.
