# `kernels benchmark` reports a false pass when `verify_*` reuses `self.out`

[Filed as huggingface/kernels#1124](https://github.com/huggingface/kernels/issues/1124) · [Reproduce with the real CLI](verify-buffer/README.md) · [Local regression tests](hf-benchmark-output.md)

### Description

`kernels benchmark` reports `"verified": true` for a kernel that writes `[1, 2]` when the reference writes `[1, 1]` into the same buffer. Returning those same ones in a fresh tensor correctly fails verification.

In [run_benchmark_class](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/kernels/src/kernels/_internals/cli/benchmark.py#L512-L520), `verify_fn()` runs before `torch.allclose` reads `instance.out`. By then both tensors contain the reference values. This is easy to hit when preallocating outputs to avoid allocations in the timed reference.

### Impact on benchmark results

This is a correctness defect in the benchmark's verification gate. When a `verify_*` method writes its reference into storage overlapping `instance.out`, an incorrect kernel can be marked `verified: true`. The [result record](https://github.com/huggingface/kernels/blob/1277d2d6d9d8a48ca2a0369cd881a385db02b402/kernels/src/kernels/_internals/cli/benchmark_results.py#L140-L157) retains that flag and the [CLI can save or push records to a Hub dataset](https://github.com/huggingface/kernels/blob/1277d2d6d9d8a48ca2a0369cd881a385db02b402/kernels/src/kernels/_internals/cli/benchmark.py#L850-L869). This can make an invalid optimization appear to pass validation. The reproducer establishes a false pass in the runner. It does not establish that an existing deployed kernel or published dataset contains one.

The same call order appears in the source of 24 published `kernels` wheels from 0.12.0 through 0.19.3. I also reproduced `shared True / independent rejected / correct True` on the released 0.19.3 CPU runner. [Current main](https://github.com/huggingface/kernels/blob/1277d2d6d9d8a48ca2a0369cd881a385db02b402/kernels/src/kernels/_internals/cli/benchmark.py#L512-L520) still calls the reference before comparing. The trigger requires overlapping storage. A static inspection of 59 benchmark scripts (180 `verify_*` methods) in [kernels-community at 0d37d34](https://github.com/huggingface/kernels-community/tree/0d37d3404139f08337764dd6a77ee28be0775de9) found no confirmed example that overwrites the kernel output in that way. The number of affected historical runs or records is therefore unknown. A runner-level regression test would protect future benchmark submissions using reused output buffers.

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

Observed on 0.19.1, 0.19.3 (CPU), and `main` at `8d5cd42b5`

```text
shared True
independent rejected
correct True
```

The [same example using the unmodified CLI and local loader](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/389a62e6974db1d15c7ef23f5626a5a431d3efee/docs/verify-buffer) runs offline without model weights or a kernel build.

### Expected behavior

Both incorrect cases should raise `Verification failed for rows`. The correct case should still pass. The error of 1 is well above the default tolerance.

### Environment

- Kernels 0.19.1 and 0.19.3 released wheels, plus 0.20.0.dev0 at `8d5cd42b5e41fb35607737fe3f4a7df6df57f59b`
- CPython 3.12.14, Ubuntu 24.04.5 LTS, aarch64
- PyTorch 2.14.1+cpu and 2.14.1+cu130 (NVIDIA GB10, CUDA 13.0)

### Additional context

A detached copy taken before `verify_fn()` caught the shared-buffer error on CPU and GB10. It costs one temporary output and an extra synchronization outside the timing loops.

**Compatibility check.** Always comparing that copy would break benchmarks that assemble their actual output inside the verifier. In [rotary](https://github.com/huggingface/kernels-community/blob/0d37d3404139f08337764dd6a77ee28be0775de9/rotary/benchmarks/benchmark.py#L58-L72), `self.out` is still `None` before verification. [aiter-rope](https://github.com/huggingface/kernels-community/blob/0d37d3404139f08337764dd6a77ee28be0775de9/aiter-rope/benchmarks/benchmark.py#L16-L25), [triton-kernels](https://github.com/huggingface/kernels-community/blob/0d37d3404139f08337764dd6a77ee28be0775de9/triton-kernels/benchmarks/benchmark.py#L10-L49) and [gpt-oss-triton-kernels](https://github.com/huggingface/kernels-community/blob/0d37d3404139f08337764dd6a77ee28be0775de9/gpt-oss-triton-kernels/benchmarks/benchmark.py#L10-L49) preallocate a placeholder and replace it with the assembled kernel result, separate from the reference.

I ran one base workload from each of these four files on CPU with PyTorch stand-ins for the device operators. The current runner accepted all four correct results and rejected all four injected errors. My unconditional snapshot raised on rotary and rejected the other three correct results. This test concerns the runner. It does not measure the device kernels.

Would you prefer to preserve the pre-verification value for a reused buffer while still supporting an independently assembled result, or make output assembly an explicit step before verification?

I used Codex to investigate, reproduce, test a local fix and draft this report. A focused prompt to reproduce the work is

> Test benchmark verification with a reference that overwrites the output, a fresh reference tensor and a correct shared-buffer control. Cover partially overlapping views and reassignment of self.out. Preserve the kernel output before running the reference, leaving tolerances and timing loops unchanged. Check compatibility with scripts that assemble the actual output during verification.
