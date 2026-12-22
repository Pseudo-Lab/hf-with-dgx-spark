# Two K=8 BF16 matrix operations can differ from one K=16 on GB10

[CUDA Rust](device.rs) · [generated PTX](device.ptx) · [measured bits](../../reports/qwen4-gb10/gb10-01/mma-order.json) · [validator](check.py)

To reproduce this with one warp, fill every row of A with a 1 at index 0, a −1 at index 15, and zeros elsewhere. Fill B with ones and initialize each FP32 accumulator to 2⁻²⁴. A and B are BF16. All 128 outputs in the tile have the same exact real value, 2⁻²⁴.

| Operation on this input | First output in FP32 | Hex bits |
|---|---:|---|
| Accumulate the first eight products and then the last eight | 0 | `00000000` |
| Accumulate all 16 products in one instruction | 2⁻²⁴ | `33800000` |
| Swap the halves in both A and B before the K=16 instruction | 2⁻²⁴ | `33800000` |

A three-case integer control catches mistakes in how each lane loads and stores its fragments. The [kernel](device.rs) writes three independent matrices. The checker compares every control element to an integer dot product and every entry in a repeated-row tile to the first one. The main sweep covers 16 initial exponents, both signs of the first term, and three pairs of opposite positions. Each K=16 path differed from the two K=8 operations in 9 of 96 tiles. In the case starting at 2⁻²⁶ all three returned zero. The objective in the Qwen 4 attention kernel is to preserve the original bit pattern. A smaller error relative to real arithmetic may still break that contract.

The driver JIT and `ptxas` 13.0.88 and 13.3.33 produced identical outputs. The two offline builds each contain two `HMMA.1688` and two `HMMA.16816` instructions. [NVIDIA's PTX description of warp-level MMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) leaves BF16 accumulation order and rounding unspecified. These observations are specific to this GB10 and toolchain.

## Why this matters to a Hugging Face kernel reviewer

[The pinned benchmark runner](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/kernels/src/kernels/_internals/cli/benchmark.py#L518) accepts the difference under its tolerance. For a workload promising bitwise reproduction, use an additional bit comparison outside the timed section. The [optional bitwise comparison proposal](../hf-benchmark-bits.md) preserves the usual tolerance for other workloads.

```python
import torch

a = torch.tensor([0.0], dtype=torch.float32)
b = torch.tensor([2.0**-24], dtype=torch.float32)
assert torch.allclose(a, b, atol=1e-2)
assert not torch.equal(a.view(torch.int32), b.view(torch.int32))
```

## Reproduce the measurement

From the repository root, the first two commands only need Python's standard library. These check the pinned record and negative tests without a checkpoint, GPU, account or network access.

```bash
python3 -BES docs/mma-order/check.py
python3 -BES docs/mma-order/test_results.py
```

To run the bundled PTX on GB10, use an environment with PyTorch and `cuda.bindings`, `cuobjdump` on PATH, and at least one CUDA 13 assembler. Output must be a new path. Pass both assembler paths for the original three-way run. Each collection checks the integer controls and prints the JIT results. The offline checks above additionally pin all observed outputs and require agreement across all three builds.

```bash
python3 -B docs/mma-order/check.py --collect "$(command -v ptxas)" --output new-mma-order.json
```

To check code generation, run `bash docs/mma-order/build.sh` with `rustc 1.102.0-nightly (995a63205)`, Cargo, and the matching `rust-src` component. The script compares the emitted PTX with the checked-in copy. It only replaces that copy when run with `--write`.
