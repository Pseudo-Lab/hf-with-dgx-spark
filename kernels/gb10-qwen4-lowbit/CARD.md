---
library_name: kernels
license: apache-2.0
tags:
- triton
- rust
- cuda
- qwen4_moe
- dgx-spark
---

# Compressed Qwen4 inference on GB10

These experimental Triton and CUDA Rust kernels target the 40-layer text decoder of
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). There are two
distinct references.

* `load_lossless` preserves BF16 bit patterns using high-byte deltas with
  literal escapes. It targets the original Transformers BF16 computation.
* `load_quantized` packs routed experts with 2, 3 or 4 bits per code,
  plus scales and offsets. Packing uses weights alone. This changes the
  model. Its numerical reference is ordinary PyTorch on the same weights
  independently unpacked to BF16. Outputs can differ from the original.
* `load_microscale` is a separate lossy target. Each block of 32 expert
  weights embeds four shared scale bits in the parity of four words.
  This experimental format uses 4.0 bits per expert weight and about
  4.057 per parameter over the whole target. It requires a CUDA Rust build.
  Compare generated IDs and logits only within the same target. The
  default lossless path does not select this format.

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

### Verified multi-token decoding on one stream

For the extended lossless layout, load the local
`gb10-rmsnorm-gated` package as rms. Use the same companion attention
build as the target. Prepare the layout before entering inference mode.

```python
root = Path("/path/to/Qwen4-35B-A3B")
rms = get_local_kernel(Path("kernels/gb10-rmsnorm-gated/build").resolve())
model = low.load_lossless(root, dense="extended")
low.prepare_(model)
draft = low.load_mtp(root, depth=2)
with (
    torch.inference_mode(),
    low.decoder(
        model, attn, rms=rms, router=True, accelerated=True, draft=draft
    ) as runner,
):
    ids = torch.tensor([[1, 2, 3]], device="cuda", dtype=torch.long)
    generated_ids, _ = runner.generate(ids, 32)
```

Omit the draft to run one token per target step. Optional proposals use
the local MTP tensors or a separately downloaded
[RadixArk DFlash2 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8).
The proposal head defaults to two-bit codes. To try a one-bit MTP search,
load the local `gb10-binary-draft` kernel and pass it to
`low.load_mtp(root, depth=5, adaptive=True, binary=binary)`.
The target chooses every emitted ID from its full vocabulary. Only the accepted prefix advances its live
cache. Greedy decoding of a lossy target can still change the answer.

For seven parallel proposals from the pinned
[DFlux weights](https://huggingface.co/SJTU-DAI-Sys/Qwen4-35B-A3B-DFlux/tree/0472de7712b894087f2fa9b59d8a9f6ae3cac2c4),
use `low.load_dflux(root, draft_dir, rust=binary, block_bits=4)` with one
stream and a capacity of 2048. This variant uses W1A8 proposal search,
rescoring 128 candidates per position and correcting the top 16.
Only the target can commit a token. The code checks the SHA-256 of the
weight file and loads no remote Python. Omit `block_bits` to keep the
five proposal blocks in BF16. Use 4 or 8 for their Q, output and MLP
projections. The two-bit proposal default above applies to MTP and DFlash2.

DFlux also accepts `cost=4`, `8` (default), `20` or `24`. These percentages
set the extra cost per position when choosing the verification width.
Use `ko_prefix=65536` to limit proposal search to 72,480 rows including
Hangul tokens. EOS is masked in local coordinates. The top 128 are mapped
back to global IDs before rescoring and correction. The target still
uses all 248,320 rows.

For DFlux, set `shared_graph=True` in `load_dflux` to process one to
eight newly committed inputs with a single eight-row context graph.
Padding writes go to scratch slots replaced before the attention read.
This option kept candidate IDs and FP32 confidence values stable against
one-token replay for the tested code and diary prompts. The verifier
still chooses its own width. The default uses one graph per input width.

Two options can be used independently on a fresh extended model.
`low.prepare_(model, rust_experts=True)` converts the lossless target
experts once. Each 64 weights use 11.5 bits per value plus a literal
table. The converter checks all BF16 bits before releasing the previous
buffer. To pack only the proposal's Q and output projections and routed
experts, call `low.load_mtp(root, depth=5, adaptive=True, binary=binary,
projection_bits=(8, 4))` with the local `gb10-binary-draft` package.
The two widths each accept 4 or 8. No calibration text is needed.
All accepted outputs still come from the verifier.

### Sharing projections across verification positions

Use a fresh process and the four local packages built from one revision.
Set `root` to the model snapshot including its local MTP weights. This
example uses synthetic token IDs to show the package API. For chat, use
the checkpoint's chat template and an unpadded integer tensor.

```python
from pathlib import Path

import torch
from kernels import get_local_kernel

root = Path("/path/to/Qwen4-35B-A3B")

def local(name):
    return get_local_kernel((Path("kernels") / name / "build").resolve())

low = local("gb10-qwen4-lowbit")
attn = local("gb10-qwen4-attention")
rms = local("gb10-rmsnorm-gated")
binary = local("gb10-binary-draft")
model = low.load_lossless(root, dense="extended")
low.prepare_(model, rust_experts=True, rust_qkv=True)
draft = low.load_mtp(root, depth=7, adaptive=True, binary=binary,
                     projection_bits=(8, 4))
with (
    torch.inference_mode(),
    low.decoder(
        model, attn, rms=rms, router=True, accelerated=True, draft=draft,
        screen_head=True, screen_bits=4, retain_prefill=True, rust_gate_kv=True,
    ) as runner,
):
    ids = torch.tensor([[1, 2, 3]], device="cuda", dtype=torch.long)
    generated_ids, _ = runner.generate(ids, 32)
```

`rust_qkv` repacks the linear-attention projections once. `rust_gate_kv`
adds private, lossless copies for the shared expert gates, routers,
sparse-attention keys, values and indices. `retain_prefill` keeps dense
BF16 projections in memory while the decoder is open. The four-bit
index bounds the scores of possible winners. Surviving vocabulary rows
are scored with the original weights. Use the full-logit path when you
need scores for all tokens.

Install the benchmark extra in the GB10 environment used for the build.
From the local kernel source directory, run the following commands after
building the package. These synthetic tests require no model weights.

```bash
python -m pip install "kernels[benchmark]==0.19.1"
HF_HUB_OFFLINE=1 kernels benchmark ./build --warmup 5 --iterations 25
```

The setup checks both tied maxima and the two EOS choices. It compares
the raw BF16 bits of retained scores before timing.

### Hardware and supported paths

The PTX targets SM 12.1 on NVIDIA GB10, with the pinned CUDA, cuBLAS and
PyTorch build. The Python code loads the PTX through CUDA Python bindings.
Review the source and use `check_ptx.py --build --recompile` in the
source checkout to compare local builds and packaged code. No build or
benchmark uploads a kernel to the Hub.

On the accelerated path, the prompt uses CUDA Rust for expert routing,
selected lossless expert products and output mixing. Several verification
positions can share one weight read. A batch of up to 16 independent
prompts uses separate caches with a common decoding graph. Use
`runner.batch(n)` with no draft for this mode. For a single prompt,
`capacity=32768` accommodates up to 32,768 live positions including the
prompt. The optional `screen_head=True` uses conservative bounds to skip
rows during greedy selection. Requesting full logits evaluates all rows.
The setup checks and regression results apply to the supported model,
environment and tested cases.

### GB10 measurements

The [full-model measurements](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/a77eec2aa3aa047f1bd025e7eae84127ea564252/reports/qwen4-gb10/rust.md)
separate the contribution of each kernel from the combined decoder.
With the last example's settings, private gate and sparse attention
projections raised aggregate decode throughput from 66.39 to 66.77
tokens/s (+0.57%) on one GB10 and cost 178.2 MiB of extra storage.
All 192 timed sequences across four configurations and two passes
matched greedy Transformers (24 batch-one inputs per pass, 512 tokens).
The [repeat measurements](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/a77eec2aa3aa047f1bd025e7eae84127ea564252/reports/qwen4-gb10/public-panel.md) show why the paired change
within a process matters. Separate runs can differ by more than 1%. See the [run instructions](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/a77eec2aa3aa047f1bd025e7eae84127ea564252/kernels/gb10-qwen4-lowbit/README.md)
and [answer quality study](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/a77eec2aa3aa047f1bd025e7eae84127ea564252/reports/qwen4-gb10/answer-changes.md).

## Optional lossless packing of two tables

For a fresh Qwen4 model with a W3 PLE table and untied input and output
weights, call `api.compact_embeddings_(model)` once after `api.load_cache`
and before `api.prepare_`. Save portable weights before replacing any tables.
The new buffers preserve the BF16 input embeddings and FP16 scale bits of
the existing W3 table. Keep them immutable through graph replay. The W3
table itself was quantized earlier. This storage change does not recover
original BF16 weights. Irregular reads can cost time, especially in prefill.
