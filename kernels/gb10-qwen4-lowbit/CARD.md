---
library_name: kernels
license: apache-2.0
tags:
- triton
- qwen4_moe
- dgx-spark
---

# Compressed Qwen4 inference on GB10

These experimental Triton kernels target the 40-layer text decoder of
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). There are two
distinct references.

* `load_lossless` preserves BF16 bit patterns using high-byte deltas with
  literal escapes. It targets the original Transformers BF16 computation.
* `load_quantized` packs routed experts with 2, 3 or 4 bits per code,
  plus scales and offsets. Packing uses weights alone. This changes the
  model. Its numerical reference is ordinary PyTorch on the same weights
  independently unpacked to BF16. Outputs can differ from the original.

Use a reviewed local build of this package and the companion
`gb10-qwen4-attention` package with an offline, trusted model directory.
The test stack is NVIDIA GB10 (SM 12.1), PyTorch 2.14.1+cu130
(`5c488690`), cuBLAS 13.1.1.3, Transformers 5.27.1 and Triton 3.8.0.
Use the default SDPA and MoE dispatch without autocast, FLA or
causal-conv1d. GPU initialization and synthetic checks happen outside the
timed decode loop.

```python
from pathlib import Path
import torch
from kernels import get_local_kernel

low = get_local_kernel(Path("kernels/gb10-qwen4-lowbit/build").resolve())
attn = get_local_kernel(Path("kernels/gb10-qwen4-attention/build").resolve())
model = low.load_lossless(Path("/path/to/Qwen4-35B-A3B"))
with torch.inference_mode(), low.decoder(model, attn) as runner:
    ids = torch.tensor([[1, 2, 3]], device="cuda", dtype=torch.long)
    generated_ids, _ = runner.generate(ids, 32)
```

Use one caller per immutable model and a single GPU. Supply an unpadded,
contiguous batch of one with no image or video inputs. This greedy decoder
requires prompt length plus generated length minus one at most 2,048.
Do not modify hooks, weights, configuration, backend settings or streams
inside this context. A successful bit comparison on tested inputs is not a
proof for other devices, software versions or arbitrary inputs. Neither
the package nor its offline study includes model weights.
