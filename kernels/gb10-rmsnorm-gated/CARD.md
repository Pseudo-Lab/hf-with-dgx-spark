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
    y = k.rms_norm_gated_gb10(x, gate, w)
```

Use the Transformers mapping key `RMSNormGated` with one of these layers.

- `RMSNormGatedGB10` targets inference on NVIDIA GB10, PyTorch
  2.14.1+cu130 (commit `5c488690`) and Triton 3.8.0. It requires contiguous
  16-byte aligned BF16 tensors on the current device, width 128, sigmoid,
  epsilon 1e-6, fewer than 2^29 elements and autocast disabled. The first
  call builds a 256 KiB FP32 table covering every BF16 gate pattern and
  checks a synthetic input once per device. Subsequent calls launch a
  single warp per row with an explicit reduction tree and BF16 rounding
  at both layer boundaries. Unsupported cases and a failed bit check use
  eager alone. Warm up before CUDA graph capture.
- `RMSNormGatedExact` runs the ordered kernel and the eager reference. It
  checks the output bit patterns and substitutes the reference at every
  mismatch. The extra reference pass adds latency.
- `RMSNormGatedOrdered` uses the ordered kernel without a reference pass.
  This is equivalent to `rms_norm_gated_exact(..., checked=False)`. It
  follows the CUDA reduction order of PyTorch 2.14.1 for 128 channels.
  Bitwise equivalence on unseen inputs is unverified.
- `RMSNormGated` exposes the original experimental `rms_norm_gated`
  implementation for previous benchmarks. It can change generated tokens.

The ordered kernel requires SM 12.1 and 16-byte aligned inputs in addition
to the conditions above. Other supported inputs use eager PyTorch. The
checked guarantee is local to this layer for the same inputs in eager
inference. Other model operations and sampling can still change outputs.

### Using the GB10 layer in Transformers

Start with an unmodified, evaluated Qwen4-35B-A3B model on GB10. The
Transformers mapping key and the exported implementation have different
names. Select the latter explicitly. Scope the mapping to the 30 gated
norms so it leaves other kernel choices alone.

```python
import kernels

repo_id = "{{ repo_id }}"
repo = kernels.LayerRepository(
    repo_id,
    layer_name="RMSNormGatedGB10",
    version={{ version }},
    trust_remote_code=[repo_id],
)
norms = [
    block.linear_attn.norm
    for block in model.model.language_model.layers
    if hasattr(block, "linear_attn")
]
assert len(norms) == 30
with kernels.use_kernel_mapping({"RMSNormGated": {"cuda": repo}}):
    for layer in norms:
        kernels.kernelize(layer, mode=kernels.Mode.INFERENCE, use_fallback=False)
```

The forward replacements persist on these instances when the context
exits. Use `torch.inference_mode()` when generating. For a reviewed Hub
commit, pass `revision=...` in place of `version=...`. An unavailable
mapping raises an error here. Unsupported individual tensors still use
the layer's eager implementation.

### GB10 measurements

On one GB10, the median warm time for a 32-by-128 BF16 input fell from
48.29 to 8.26 microseconds. Replacing this layer alone reduced the time
to generate 32 tokens by 1.55% and 1.51% on the two test prompts.
The GB10 version matched all 117,719,040 inspected layer outputs bitwise.
See the [full-model measurements](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/a77eec2aa3aa047f1bd025e7eae84127ea564252/reports/qwen4-gb10/single.md)
and [reproduction guide](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/a77eec2aa3aa047f1bd025e7eae84127ea564252/kernels/gb10-rmsnorm-gated/README.md).

### Run the local benchmark

Install the benchmark extra in the GB10 environment used for the build.
From the local kernel source directory, run the following commands after
building the package. These synthetic tests require no model weights.

```bash
python -m pip install "kernels[benchmark]==0.19.1"
HF_HUB_OFFLINE=1 kernels benchmark ./build --warmup 5 --iterations 25
```

The benchmark times gated normalization separately from decoding.
