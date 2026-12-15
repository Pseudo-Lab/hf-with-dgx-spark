---
library_name: kernels
license: apache-2.0
tags:
- rust
- cuda
- dgx-spark
- qwen4_moe
---

# Binary draft vocabulary search on GB10

Use this experimental kernel to **propose** vocabulary candidates for
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
One sign bit per weight, a mean magnitude per group and dynamic INT8 inputs
give approximate scores without calibration data. A verifier must check
every proposal against the target model before emitting any token.

Builds target NVIDIA GB10 (SM 12.1) with CUDA 13 and a compatible driver.
The Rust source compiles to PTX. The CUDA driver loads the packaged PTX
in the active PyTorch context before graph capture. The Python host uses
the CUDA bindings included with the tested Linux PyTorch distribution.

```python
from pathlib import Path

import torch
from kernels import get_local_kernel

kernel = get_local_kernel(Path("build"))
with torch.inference_mode():
    weight = torch.randn(32768, 2048, device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(1, 2048, device=weight.device, dtype=weight.dtype)
    draft = kernel.prepare_binary_draft(weight, group=256)
    ids = draft.project(hidden).topk(128).indices
```

Use finite, contiguous BF16 CUDA matrices. The vocabulary has 32 to 1,048,576
rows, in multiples of 32, and 2,048 columns. One to eight hidden rows per
call are supported. Keep the buffers on the original GPU and unchanged.
Do not feed these scores into sampling or a target API. The standalone
benchmark compares with the same quantized computation expanded in PyTorch.
It does not measure text generation or the original BF16 projection.
