---
library_name: kernels
license: apache-2.0
tags:
- cuda
- rust
- tvm-ffi
- qwen4_moe
- dgx-spark
---

# Qwen4 RMSNormGated on NVIDIA GB10

This local experiment uses the experimental Rust CUDA Oxide backend of the Hugging Face kernel builder. The model uses 128 channels per row and a sigmoid gate. It has been tested with the Qwen4-35B-A3B text decoder on one GB10. No Hub repository or remote build is required.

```python
from pathlib import Path

import torch
from kernels import get_local_kernel

gate = get_local_kernel(Path("YOUR_LOCAL_BUILD") / "build")
with torch.inference_mode():
    gate.prepare()  # before CUDA graph capture
    x = torch.randn(32, 128, dtype=torch.bfloat16, device="cuda")
    g = torch.randn_like(x)
    w = torch.ones(128, dtype=x.dtype, device=x.device)
    y = gate.rms_norm_gated_gb10(x, g, w)
```

The kernel requires the validated PyTorch 2.14.1+cu130 build, Apache TVM FFI and a GB10 with compute capability 12.1. It is inference only. Use contiguous aligned BF16 tensors on the current CUDA device, epsilon 1e-6, no autocast, and the standard sigmoid. Each of `x` and `g` must have the same shape with a final dimension of 128, and `w` must be a vector of length 128. Unsupported inputs raise an exception.

The first call builds a 256 KiB sigmoid table and checks all 65,536 gate encodings. Subsequent calls reuse this table. The custom Rust launch preserves the validated FP32 reduction order and BF16 rounding points. Tests compare raw bits on the pinned stack. Other hardware, training, and untested inputs are outside this claim.

See the local README for the patched builder, benchmark controls, raw results, and limitations. The repository identifier in `build.toml` is reserved for testing the local cache layout. No binary is included.
