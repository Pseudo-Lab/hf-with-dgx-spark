---
library_name: kernels
license: apache-2.0
tags:
- rust
- cuda
- dgx-spark
- qwen4_moe
---

# Binary vocabulary search and packed draft projections on GB10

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

## Optional single-row draft

For group 256 and vocabulary sizes 15,296, 23,488, 39,840, 72,480 or
248,320, pass `single_row=True` to `prepare_binary_draft`. This layout
accepts one contiguous BF16 row of width 2,048. Use a supported weight
matrix in place of the 32,768-row example above.

```python
with torch.inference_mode():
    head = torch.randn(72480, 2048, device=hidden.device, dtype=hidden.dtype)
    one = kernel.prepare_binary_draft(head, group=256, single_row=True)
    scores = one.project(hidden)
    ids = one.select128(scores)
    assert torch.equal(ids, scores.topk(128, -1, sorted=False).indices)
```

`select128` returns 128 INT64 column indices for that row in the order
of unsorted CUDA `topk`. The implementation checks the exact PyTorch build,
`2.14.1+cu130` at `5c4886908584029761b579af026dcfb627c84070`, because tie
order can change. Keep the assertion outside the generation loop. Map
subset columns to the original vocabulary IDs before target verification.

## Packed DFlash2 and DFlux projections

`prepare_block_linear` packs a contiguous BF16 CUDA weight matrix once.
Use 4 or 8 signed bits for weights and dynamic signed INT8 inputs in groups
of 128. Each group has a separate FP32 scale. The inclusive weight cost
is 4.25 or 8.25 bits per parameter. No calibration data is required.

```python
from pathlib import Path

import torch
from kernels import get_local_kernel

api = get_local_kernel(Path("build"))
with torch.inference_mode():
    w = torch.randn(2048, 6144, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(8, 6144, device=w.device, dtype=w.dtype)
    layer = api.prepare_block_linear(w, bits=4)
    assert layer(x).shape == (8, 2048)
```

The projection consumes eight contiguous rows. It accepts 2048, 4096 or 6144
columns and 16 through 65536 output channels in multiples of 16.
The DFlux attention output uses a `[2048, 4096]` weight matrix.
Keep weights within ±65536 and inputs within ±2³². Prepare outside graph
capture and use inference mode. Match the same grouped integer calculation
when testing bits. The approximation can change a proposal. Only a separate
target verifier can decide which tokens to emit.

### One MTP position with routed projections

`prepare_mtp_projection` accepts the Qwen4 BF16 proposal weights for Q
`[8192,2048]`, output `[2048,4096]`, stacked gate/up `[256,1024,2048]`
or down `[256,2048,512]`. Set `bits=4` or `bits=8`. For routed calls,
pass eight contiguous CUDA int64 IDs in `0..255`. Gate/up shares a single
input row. Down has one input per selected expert in the same order.
Every group of 128 activations receives a fresh INT8 scale. Q and output
take one input row without IDs. The same magnitude limits apply.

```python
with torch.inference_mode():
    w = torch.randn(8192, 2048, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, 2048, device=w.device, dtype=w.dtype)
    op = api.prepare_mtp_projection(w, bits=8)
    assert op(x).shape == (1, 8192)
```

### Four or eight independent MTP proposals

Use the same prepared projections for a fixed batch of four or eight
requests, with one position per request. Q and O preserve leading
dimensions. Routed projections produce one row per expert in input order.
Only use the outputs to propose tokens for a separate target to verify.

| Projection | Call | BF16 input | BF16 output |
|---|---|---|---|
| Q | `op.project_batch(x)` | `[N, 2048]` | `[N, 8192]` |
| O | `op.project_batch(x)` | `[N, 4096]` | `[N, 2048]` |
| Gate and up | `op.project_routes(x, ids)` | `[N, 2048]` | `[8*N, 1024]` |
| Down | `op.project_routes(x, ids)` | `[8*N, 512]` | `[8*N, 2048]` |

Pass a contiguous CUDA int64 `ids` tensor of shape `[N, 8]`. Supply
valid indices from 0 to 255. Only the low byte is used for addressing,
so the fast path cannot diagnose invalid indices. Use the same order
for the down inputs and both calls. The projection kernels do not
apply routing weights. In the example above, Q can also process four
independent rows at once.

```python
with torch.inference_mode():
    xs = torch.randn(4, 2048, device=w.device, dtype=w.dtype)
    batched = op.project_batch(xs)
    separate = torch.cat([op(row) for row in xs.split(1)])
    assert torch.equal(batched.view(torch.int16), separate.view(torch.int16))
```

### GB10 measurements

On one GB10, replacing just the two-bit vocabulary search with Rust
W1A8 raised aggregate decode throughput from 61.67 to 62.43 tokens/s
(+1.24%). Across 192 batch-one requests of 512 tokens, the verified token
sequences matched greedy Transformers. This measures the full speculative
decoder. Individual proposals can differ or be rejected.
See the [controlled comparison](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/a77eec2aa3aa047f1bd025e7eae84127ea564252/reports/qwen4-gb10/rust.md)
and [reproduction guide](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/a77eec2aa3aa047f1bd025e7eae84127ea564252/kernels/gb10-binary-draft/README.md).

### Run the local benchmark

Install the benchmark extra in the GB10 environment used for the build.
From the local kernel source directory, run the following commands after
building the package. These synthetic tests require no model weights.

```bash
python -m pip install "kernels[benchmark]==0.19.1"
HF_HUB_OFFLINE=1 kernels benchmark ./build --warmup 5 --iterations 25
```

These timings cover proposal and shortlist operations. Full generation also
includes verification by the target model.
