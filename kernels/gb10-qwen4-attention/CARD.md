---
library_name: kernels
license: apache-2.0
tags:
- triton
- cuda
- rust
- qwen4_moe
- dgx-spark
---

# Qwen4 attention on NVIDIA GB10

This experimental inference package targets the BF16 text decoder of
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). It contains
Triton kernels for one-query grouped attention, sparse selection and cache
preparation, partial RoPE with RMSNorm, Gated DeltaNet, depthwise convolution,
residual mixing and indexed expert projections. The package also contains
SM 12.1 PTX compiled from Rust for the sparse attention indexer. It loads
on the active PyTorch stream through cuda.bindings.

The tested stack is NVIDIA GB10 (SM 12.1), PyTorch 2.14.1+cu130
(`5c488690`), Triton 3.8.0 and Transformers 5.27.1. The expert specialization
also requires cuBLAS 13.1.1.3. The reference uses Transformers' built-in
PyTorch paths with SDPA and no FLA or causal-conv1d extensions. Optimized
calls require inference without autocast. The SDPA and expert kernels run
synthetic bit checks once per device, operator and supported row count.
A different dispatch choice or failed check retains the original operator.
For unmodified, versioned DeltaNet parameters the combined convolution and
recurrent path also checks all 65,536 BF16 inputs per head before using a
compressed FP32 decay table. The 30 tables occupy 47.81 MiB, plus shared
indexing storage. No model output is recomputed to check it on the hot path.

After reviewing the code, use an explicit allowlist.

```python
import torch
from kernels import get_kernel

repo = "{{ repo_id }}"
k = get_kernel(repo, version={{ version }}, trust_remote_code=[repo])
q = torch.randn(1, 16, 1, 256, dtype=torch.bfloat16, device="cuda")
key, value = torch.randn(2, 1, 2, 2048, 256, dtype=q.dtype, device=q.device)
mask = torch.ones(1, 1, 1, 2048, dtype=torch.bool, device=q.device)
with torch.inference_mode():
    output = k.decode_attention(q, key, value, mask)
```

The result has the shape of `q`. This follows the masked, packed SDPA call
with two KV heads, eight query heads per group and scale 1/16. The specialized path
supports 1, 2, 3 or 4 batch rows with at most 1,048,576 keys in total, or
8 rows with at most 1,024 keys per row.

For a stock, unquantized Qwen4 model in evaluation mode, wrap generation
in `with torch.inference_mode(), k.optimize(model):`. The adapters are local
to that model and restored on exit. Use one caller per model, a dynamic
cache and batch size 1, 2, 3, 4 or 8. Batched sparse indexing, rotary
embeddings and chunked prefill support up to 8,192 input tokens in total.
For short appends to a single-row cache the adapter passes shared KV views
to the same efficient SDPA backend. The expert kernel reuses selected
weights across 3, 4 or 8 token rows and restores the original top-k order.

Keep weights and module configuration fixed inside the context. Load the
model before entering inference mode for versioned weights. Graph replay
requires single-row decode. Leave the optional `graphs` flag off when using
hooks or sharing streams. The separate gated RMSNorm package is optional.

Bit comparisons cover the pinned backend and tested inputs. New versions,
other attention implementations and sampling configurations need independent
verification. See the [reproduction guide](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/a77eec2aa3aa047f1bd025e7eae84127ea564252/kernels/gb10-qwen4-attention/README.md).

For Qwen4 windows whose group count does not exceed its selection budget
of 512, the mask can be formed directly from live token ranks. The separate
bounded implementation is used by the companion GB10 low-bit package to
replay a full decoder graph on one unpadded stream through position 2,048.
It still updates the group's key and compression tail. The public
`decode_attention` API and the default model adapter keep their dynamic lengths.

The companion stream decoder has a private causal path for 1 to 8
consecutive query positions. It shares read-only projections across
positions. A query can only see its live prefix. For three or more
positions the recurrent update retains a key, a delta vector and a
decay scalar per head and step. A separate graph applies exactly the
committed updates to the original FP32 state, in the same order.
These internal graph operations require the companion model's private
cache layout. They do not alter the public SDPA entry point.

For a single initial unpadded prefix of 2,049 to 32,768 tokens the internal
indexer can compute just the causal blocks, match the pinned FP32 batched
product with cuBLAS 13.1.1.3, and send a bit per group to the mask builder.
The Rust selector resolves cutoff ties by group ID on this stack. The
top-k API makes no cross-backend tie guarantee. Direct indexer calls
keep ordered indices. A separate path uses the same selection rule for
bounded decode. Retest when changing the backend or checkpoint.

The optional prefill kernels consume group bits directly in BF16 attention
and prepare Gated DeltaNet systems in FP32. The unit-triangular solver
uses the observed eight-row reduction order. These kernels depend on the
pinned algorithms. See the [prefill guide](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/a77eec2aa3aa047f1bd025e7eae84127ea564252/kernels/gb10-qwen4-attention/PREFILL.md) for gates, limits and reproduction.

### GB10 measurements

On a single GB10, replacing only the six attention operations reduced
the time to generate 32 tokens by 9.86% for a 49-token Korean prompt and
11.56% for an 847-token code prompt. This comparison used batch size one
without graph replay. The [measurements and bit checks](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/a77eec2aa3aa047f1bd025e7eae84127ea564252/reports/qwen4-gb10/attention.md)
also cover the optional decoder optimizations separately.

### Run the local benchmark

Install the benchmark extra in the GB10 environment used for the build.
From the local kernel source directory, run the following commands after
building the package. These synthetic tests require no model weights.

```bash
python -m pip install "kernels[benchmark]==0.19.1"
HF_HUB_OFFLINE=1 kernels benchmark ./build --warmup 5 --iterations 25
```

The workloads cover decode attention and group selection. See the
full-model measurements above for the effect on generation.

### Optional CUDA Rust prefill

Enter `with kernel.rust_scan() as calls:` before a single-stream prefill or graph capture. The ordered scan covers 256 to 32,768 tokens on qualified GB10 runs. It retains the original FP32 reduction order and returns BF16 activations and a final FP32 state. `calls["delta_scan"]` counts launches from Python, including captures and excluding replays. The original implementation handles other layouts and unsupported configurations. See the [numerical tests and measurements](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/1).

### Inline decay on the same GB10 build

For a fresh single request, run the model with the optional preparation
and scan scopes together. Pass the original Qwen 4 text model and its
tokenized CUDA inputs. Use a sequence of 256 to 32,768 tokens.

```python
with (
    torch.inference_mode(),
    k.optimize(model),
    k.fused_delta_prepare(inline_decay=True) as prepared,
    k.rust_scan() as scanned,
):
    model(**inputs, use_cache=True, logits_to_keep=1)
print(prepared.get("fused_delta_inline", 0), scanned.get("delta_scan", 0))
```

A zero count means that the scope did not launch that kernel. The
preparation kernel forms decay coefficients from FP32 cumulative sums
inside the block. The device check compares five output tensors on a
synthetic input before first use. On the tested software and hardware,
the stand-alone exponential matched CUDA PyTorch for all 4,278,190,082
non-NaN binary32 inputs, including both infinities. This check does
not cover arbitrary NaN payloads or other CUDA builds.

The optional `k.fused_delta_prepare(panels=True)` also computes decay
in the block. Read `prepared.get("fused_delta_panels", 0)` for its own
launch count. This schedule reads Q and K twice to keep only the scales
between panels. It stages solved columns in groups of 32 rows before
writing the transposed result. It runs its own first-use comparison and
uses the same layout and software checks as inline decay. The low-bit
example CLI accepts `--delta-panels` with either Spark preset. The flag
only affects eligible prefills.

Recompiling the packaged PTX requires the CUDA 13.0
[libdevice bitcode](https://docs.nvidia.com/cuda/archive/13.0.1/libdevice-users-guide/basic-usage.html)
selected by `compile.sh`. The build links NVIDIA's device math code
into the kernels. The package does not ship the bitcode file.
See the [NVIDIA CUDA Toolkit terms](https://docs.nvidia.com/cuda/archive/13.0.1/eula/index.html)
for NVIDIA components.

### Reuse for edits within one trusted session

Use `kernel.reuse_qsa()` and `kernel.reuse_delta(max_bytes=...)` inside one private, immutable stream decoder. Validation compares the packed attention inputs and mask, or the raw DeltaNet inputs and full-shape cumulative decays, before reusing earlier results. The byte limit applies to retained DeltaNet tensors only. Use one CUDA stream and close both contexts before switching callers.

### Optional sparse prefill

Enter `with kernel.pipelined_qsa() as calls:` alongside `kernel.optimize(model)` for a single unpadded input of 2,049 to 32,768 tokens. A warp skips QK work only if no query selects a key in its region. It preloads key fragments and shares rounded BF16 probabilities in aligned groups. Full sparse prefill bypasses this path during graph capture. `calls["attend_prefetch"]` counts host dispatches, normally ten per full prefill here. Suffix-only reuse keeps the original path. Signed zero matters for subnormal values. The [experiment and boundary tests](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/1) identify the measured builds.
