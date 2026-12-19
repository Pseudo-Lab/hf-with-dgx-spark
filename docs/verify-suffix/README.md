# Which setup and reference does a benchmark use?

`Probe.benchmark_decode` should run on one row. `Probe.benchmark_benchmark_decode` should run on eight. The second method changes row eight on purpose. On [0.19.1](https://github.com/huggingface/kernels/tree/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f) and [4bba8ae](https://github.com/huggingface/kernels/tree/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01), both methods get one row. The CLI returns success with one verified row named `Probe.decode`.

[Reproducer](benchmark.py) · [Local patch and regression test](../benchmark-suffix.diff) · [Recorded outcomes](../../reports/qwen4-gb10/gb10-01/hf-suffix.json) · [Draft for maintainers](issue.md)

## Cause

The [CLI convention](https://github.com/huggingface/kernels/blob/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01/docs/source/cli-benchmark.md#L327-L330) pairs methods by the text following the prefix. The [runner](https://github.com/huggingface/kernels/blob/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01/kernels/src/kernels/_internals/cli/benchmark.py#L482-L511) uses `replace("benchmark_", "")`. This removes the same string inside the workload name too. The second method gets `setup_decode` and `verify_decode`. Both methods then share one result key. This happens inside one class and precedes the [separate issue involving multiple files](../verify-names/README.md).

The proposed one-line change strips only the leading prefix. It preserves `benchmark_decode` as the name of the eight-row workload. Teams using an unmodified CLI can choose names such as `wide_decode` instead.

## Reproduce with a CPU

Use a Python environment with PyTorch and `kernels[benchmark]`. The checker calls the `kernels` executable on PATH. Each case uses a temporary directory with a local [square kernel](../verify-names/torch-universal/__init__.py). The checker hides CUDA devices and enables offline mode for the child process. No Hub credentials, model download or GPU are needed.

```bash
# From the KREW repository root with the original CLI
python3 -BES docs/verify-suffix/check.py

# With the local patch applied to the CLI in a separate environment
python3 -BES docs/verify-suffix/check.py --fixed
```

| Second workload | Original CLI | With the patch |
|---|---|---|
| `benchmark_decode`, correct | 1 and 1 rows, one verified name | 1 and 8 rows, two verified names |
| `benchmark_decode`, error in row eight | 1 and 1 rows, one verified name | Exit 1 at the eight-row check |
| `wide_decode`, correct | 1 and 8 rows, two verified names | Same |
| `wide_decode`, error in row eight | Exit 1 at the eight-row check | Same |

The rows column describes input sizes in sorted order. The CLI visits methods in name order and stops on a failed check. With the patch, the broken `benchmark_benchmark_decode` runs first. The checker requires the expected verification diagnostic and empty JSON output on failure. It also checks script and local kernel hashes on success.

On AArch64 Linux with PyTorch 2.14.1+cpu, four cases on two versions before and after the change gave 16 CLI runs. The new unit test failed on both originals. With the change, the benchmark CLI tests passed on the release (5 passed) and on the development revision (56 passed, 5 skipped), including Hub and Jobs test modules when present. This is a standalone patch, tested separately from other proposals.

## Scope in KREW

At [cf29035](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/cf290356e672e35d9bc59c151e9ef8dd535c4fc1/kernels) all four CLI variants discovered the same 195 names across the four packages. These included 24 draft, 36 attention, 133 low-bit and 2 normalization workloads. None contained another `benchmark_` in its suffix. This checks discovery only. It does not time or execute the GPU kernels.

```bash
# Check the archived evidence and negative controls with the standard library
python3 -BES docs/verify-suffix/audit.py --git
python3 -BES docs/verify-suffix/test_suffix.py

# Inspect the current checkout using the installed runner and PyTorch
python -B docs/verify-names/inventory.py
```
