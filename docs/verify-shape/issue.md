# Benchmark verification can pass when the output is missing a row or is empty

## Description

I can get `verified=True` from `run_benchmark_class` for a tensor of shape `(0, 4)` when the reference returns a nonempty `(1, 4)` tensor. A dropped repeated row and a squeezed batch dimension also pass. The reference allocates independent storage. This can reward a benchmark for doing less work.

## Steps to reproduce

Run this with PyTorch and `kernels[benchmark]==0.19.1`. A CPU build of PyTorch is sufficient. The mock only avoids downloading a repository. The runner and comparison are real.

```python
from types import SimpleNamespace
from unittest.mock import patch

import torch
from kernels.benchmark import Benchmark
from kernels._internals.cli.benchmark import run_benchmark_class


class Rows(Benchmark):
    def setup(self):
        self.out = torch.empty(self.actual, device=self.device)

    def benchmark_copy(self):
        self.out.fill_(1)

    def verify_copy(self):
        return torch.ones(self.expected, device=self.device)


demo = SimpleNamespace(__name__="demo_abc1234")
with patch("kernels.get_local_kernel", return_value=demo):
    for Rows.actual, Rows.expected in (
        ((1, 4), (2, 4)),
        ((4,), (1, 4)),
        ((0, 4), (1, 4)),
        ((2, 4), (2, 4)),
    ):
        try:
            results, _ = run_benchmark_class(Rows, 2, 1, ".", True, "local")
            verdict = results["copy"].verified
        except RuntimeError as exc:
            if str(exc) != "Verification failed for copy":
                raise
            verdict = "rejected"
        print(Rows.actual, Rows.expected, verdict)
```

The first three comparisons and the same-shape control all print `True` on [0.19.1](https://github.com/huggingface/kernels/blob/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f/kernels/src/kernels/_internals/cli/benchmark.py#L531) and [4bba8ae](https://github.com/huggingface/kernels/blob/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01/kernels/src/kernels/_internals/cli/benchmark.py#L518).

## Expected behavior

Reject the first three comparisons and keep the control verified. Would you accept a shape equality check before `torch.allclose` in the default benchmark verifier? It could retain the current tolerances and accept a strided output of the expected shape.

## Environment

- `kernels` 0.19.1 and development revision `4bba8ae1dcd4aa65b15bd0e154690f50476e1b01`
- Python 3.12.14, PyTorch 2.14.1+cpu, Linux aarch64
- The CPU reproduction requires no CUDA or Nix build.
- The same four examples also ran with PyTorch 2.14.1+cu130 on NVIDIA GB10.

## Additional context

[Broadcasting](https://docs.pytorch.org/docs/2.14/notes/broadcasting.html) makes the repeated-row and squeezed examples compare equal. In the empty case there are zero elements left to compare. The proposed check is independent of dtype, bitwise equality, output aliasing and CUDA graph replay.

An AI coding assistant investigated the behavior and ran the reproducer. A focused prompt to reproduce the investigation is “Test benchmark verification with a missing repeated row, a squeezed batch dimension and an empty output. Use a fresh reference tensor and include a correct control. Check the current release and the development revision.”
