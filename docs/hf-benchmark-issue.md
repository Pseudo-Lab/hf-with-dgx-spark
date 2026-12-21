# `kernels benchmark` reports a false pass when `verify_*` reuses `self.out`

[Filed as huggingface/kernels#1124](https://github.com/huggingface/kernels/issues/1124) · [Reproduce with the real CLI](verify-buffer/README.md) · [Local regression tests](hf-benchmark-output.md)

### Description

`kernels benchmark` reports `"verified": true` for a kernel that writes `[1, 2]` when the reference writes `[1, 1]` into the same buffer. Returning those same ones in a fresh tensor correctly fails verification.

In [run_benchmark_class](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/kernels/src/kernels/_internals/cli/benchmark.py#L512-L520), `verify_fn()` runs before `torch.allclose` reads `instance.out`. By then both tensors contain the reference values. This is easy to hit when preallocating outputs to avoid allocations in the timed reference.

### Steps to reproduce

Run this with PyTorch and `kernels[benchmark]==0.19.1`. A CPU wheel works. The mock only replaces the local kernel loader.

```python
from types import SimpleNamespace
from unittest.mock import patch

import torch
from kernels.benchmark import Benchmark
from kernels._internals.cli.benchmark import run_benchmark_class


class Rows(Benchmark):
    def setup(self):
        self.out = torch.empty(2, device=self.device)

    def benchmark_rows(self):
        self.out.fill_(1)
        if self.case != "correct":
            self.out[1] = 2

    def verify_rows(self):
        if self.case == "independent":
            return torch.ones_like(self.out)
        return self.out.fill_(1)


demo = SimpleNamespace(__name__="demo_abc1234")
with patch("kernels.get_local_kernel", return_value=demo):
    for case in ("shared", "independent", "correct"):
        Rows.case = case
        try:
            rows, _ = run_benchmark_class(Rows, 2, 1, ".", True, "local")
            print(case, rows["rows"].verified)
        except RuntimeError as exc:
            if str(exc) != "Verification failed for rows":
                raise
            print(case, "rejected")
```

Observed on 0.19.1 and `main` at `8d5cd42b5`

```text
shared True
independent rejected
correct True
```

The [same example using the unmodified CLI and local loader](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/389a62e6974db1d15c7ef23f5626a5a431d3efee/docs/verify-buffer) runs offline without model weights or a kernel build.

### Expected behavior

Both incorrect cases should raise `Verification failed for rows`. The correct case should still pass. The error of 1 is well above the default tolerance.

### Environment

- Kernels 0.19.1 and 0.20.0.dev0 at `8d5cd42b5e41fb35607737fe3f4a7df6df57f59b`
- CPython 3.12.14, Ubuntu 24.04.5 LTS, aarch64
- PyTorch 2.14.1+cpu and 2.14.1+cu130 (NVIDIA GB10, CUDA 13.0)

### Additional context

Would you accept preserving a detached copy of the eager result before calling the reference? This caught the bad output locally on CPU and GB10 while keeping the other two results unchanged. It costs one temporary output and an extra synchronization outside the timing loops. Just storing a Python reference would still miss writes through overlapping views.

I used Codex to investigate, reproduce, test a local fix and draft this report. A focused prompt to reproduce the work is

> Test benchmark verification with a reference that overwrites the output, a fresh reference tensor and a correct shared-buffer control. Cover partially overlapping views and reassignment of self.out. Preserve the kernel output before running the reference, leaving tolerances and timing loops unchanged.
