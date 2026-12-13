---
library_name: kernels
license: apache-2.0
tags:
- triton
- qwen4_moe
- dgx-spark
---

# Gated RMSNorm for Qwen4 on NVIDIA GB10

This experimental Triton kernel fuses normalization, channel scaling and a
sigmoid output gate in the linear attention blocks of
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
The reduction runs in FP32. The normalized value and the weighted value each
round back to the input dtype, following the Transformers 5.27.1 implementation.

The fast path handles contiguous CUDA inputs with 128 channels, a shared
128-element weight vector and matching BF16 or FP16 dtypes. It targets
inference. The wrapper uses PyTorch for gradient tracking, other widths,
noncontiguous inputs and SiLU gates. Only GB10 has been tested.

After reviewing the repository, load it with an explicit allowlist.

```python
import torch
from kernels import get_kernel

repo = "{{ repo_id }}"
k = get_kernel(repo, version={{ version }}, trust_remote_code=[repo])
x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
gate = torch.randn_like(x)
w = torch.ones_like(x[0])
with torch.inference_mode():
    y = k.rms_norm_gated(x, gate, w)
```

The layer entry point is `layers.RMSNormGated`. Apply it to Qwen4 via the
`RMSNormGated` mapping. See the
[project](https://github.com/Pseudo-Lab/hf-with-dgx-spark) for reproduction instructions.
