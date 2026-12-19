# A dropped batch row can pass `kernels benchmark`

[Standalone issue draft](issue.md) · [Single patch with regression tests](../benchmark-shape.diff) · [Offline checks](check.py)

## Reproduce on a CPU

Run from the repository root with PyTorch and `kernels[benchmark]==0.19.1`. This directory is a local Python kernel. It uses synthetic tensors and runs offline.

```bash
HF_HUB_OFFLINE=1 SHAPE_CASE=empty kernels benchmark ./docs/verify-shape --iterations 2 --warmup 1 --json
python3 -BES docs/verify-shape/check.py --live
```

The first command asks for a copy of a single nonempty row. The [test kernel](torch-universal/__init__.py) receives an output with zero rows. The [reference](benchmarks/benchmark.py) returns a fresh clone of the input. Both the [release](https://github.com/huggingface/kernels/blob/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f/kernels/src/kernels/_internals/cli/benchmark.py#L531) and the [development version](https://github.com/huggingface/kernels/blob/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01/kernels/src/kernels/_internals/cli/benchmark.py#L518) reported `verified: true`.

| `SHAPE_CASE` | Actual | Reference | Before | With [shape check](../benchmark-shape.diff) |
|---|---|---|---|---|
| `missing` | (1, 4) | Two identical rows, (2, 4) | False pass | Rejected |
| `squeeze` | (4,) | (1, 4) | False pass | Rejected |
| `empty` | (0, 4) | (1, 4) | False pass | Rejected |
| `different` | (1, 4) | Two distinct rows, (2, 4) | Rejected | Rejected |
| `correct` | (2, 4), strided | (2, 4), contiguous | Verified | Verified |
| `close` | Same strided layout, values offset by 0.005 | (2, 4), contiguous | Verified | Verified |

## A small test without the CLI

```python
import torch

row = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
for actual, expected in (
    (row, row.repeat(2, 1)),
    (row.squeeze(0), row),
    (row[:0], row),
):
    assert actual.shape != expected.shape
    assert torch.allclose(actual, expected, atol=1e-2)
```

PyTorch can [broadcast](https://docs.pytorch.org/docs/2.14/notes/broadcasting.html) these pairs. With PyTorch 2.14.1 the [comparison](https://docs.pytorch.org/docs/2.14/generated/torch.allclose.html) passes even for the last pair, which has no output elements to check. For a benchmark, dropping a row changes the amount of work. An apparently verified speedup can therefore be misleading.

## Proposed behavior for discussion

Check the shape of `instance.out` against the reference tensor before comparing values. Keep the existing floating-point tolerance, stride flexibility and timing behavior. If broadcasting is intentional, the reference can explicitly expand to the expected logical output shape. Users relying on implicit broadcasting would see a change in behavior. This is a standalone patch against the unmodified CLI. The [optional bitwise patch](../hf-benchmark-bits.md) already compares shapes in strict mode. This proposal also covers the default mode.

For the patched CLI, run `python3 -BES docs/verify-shape/check.py --live --fixed`. With the [saved observations](../../reports/qwen4-gb10/gb10-01/hf-shape.json), omit `--live` and `--fixed`. The reader checks the code, package metadata, patch and CLI fingerprints. Live collection treats a nonzero exit as an expected rejection only when the CLI explicitly reports verification failure.

## What ran

There were 48 [CLI invocations](../../reports/qwen4-gb10/gb10-01/hf-shape.json) across two devices, two code revisions, two implementations and the six cases above. Within each device and revision, the patch rejected all three false passes and kept all three controls unchanged. In total it removed 12 false passes. The CPU used PyTorch 2.14.1+cpu on aarch64. The CUDA tests used PyTorch 2.14.1+cu130 on an NVIDIA GB10. The small [issue example](issue.md) also ran separately in all eight combinations of device, revision and implementation.

We added the three regression cases to both versions before testing the implementation. The benchmark CLI suite on 0.19.1 went from 4 passes and 3 failures to 7 passes on each device. On the development revision, the CLI and Hub benchmark tests went from 42 passes and 3 failures to 45 passes on GB10. On CPU the corresponding counts were 39 passes and 3 failures, then 42 passes, with 3 GPU-only tests skipped both times. Only the three new tests failed before the change.

For the local CLI runs, the executable in the environment imported a separate source tree through `PYTHONPATH`. The patch is based on the development revision. There is no switch to enable in the patched tree. The two live commands above describe the expected behavior for the corresponding tree.

## Local kernels on GB10

On the development revision plus the shape patch alone, we built and tested four [local packages](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/c4034433b5065ceea64e4cb54702f40a6e501933/kernels) from one commit. All 167 workloads returned `verified: true` with the shape check enabled. This is a compatibility test of the new check. The measurements do not establish bitwise equality or an inference speedup.

| Local package | Eager | CUDA graph | Total |
|---|---:|---:|---:|
| gb10-rmsnorm-gated | 2 | 0 | 2 |
| gb10-qwen4-attention | 3 | 33 | 36 |
| gb10-binary-draft | 4 | 18 | 22 |
| gb10-qwen4-lowbit | 21 | 86 | 107 |
| **All** | **30** | **137** | **167** |

We ran `kernels benchmark ./build --iterations 25 --warmup 5 --json --output records.jsonl` in a fresh directory for each package. The [reader](../check_hf_shapes.py) checks the saved [records](../../reports/qwen4-gb10/gb10-01/hf-shape-packages.json) against the benchmark digests, workload names, parameters, expected modes, environment, CLI revision, sample counts, medians and speed ratios. The capture compared JSON Lines from the CLI with the separate file before selecting these fields. CPU work ran alongside part of this check, so the timings are provided only to inspect CLI behavior.

Run `python3 -BES docs/check_hf_shapes.py --git` from the repository root to verify the source hashes and records without the GPU. Omit `--git` for a snapshot without Git history.

## AI assistance

An AI coding assistant investigated this behavior and prepared the local reproducer. A focused reproduction prompt is “Run the benchmark CLI on a kernel that omits a repeated row, squeezes its batch dimension or returns zero rows. Use an independent reference. Test a shape check while preserving tolerance for noncontiguous outputs of the correct shape.”
