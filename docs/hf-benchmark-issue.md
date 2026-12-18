# Benchmark verification accepts an incorrect output when the reference reuses its buffer

## Description

`kernels benchmark` reports `verified: true` for a kernel that writes `[1, 2]` when the reference fills the same output tensor with `[1, 1]`. Returning a new tensor of ones correctly rejects the same kernel. This matters for kernels that reuse an output buffer to avoid an allocation per call.

## Steps to reproduce

With PyTorch and `kernels[benchmark]==0.19.1` installed, run the following in a fresh Python process. A CPU build of PyTorch works. The stub only replaces the local package loader. The runner, device selection and comparison all come from the installed library.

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


with patch("kernels.get_local_kernel", return_value=SimpleNamespace(__name__="demo_abc1234")):
    for Rows.case in ("shared", "independent", "correct"):
        try:
            rows, _ = run_benchmark_class(Rows, 2, 1, ".", True, "local")
            print(Rows.case, rows["rows"].verified)
        except RuntimeError as exc:
            if str(exc) != "Verification failed for rows":
                raise
            print(Rows.case, "rejected")
```

On 0.19.1 and the [latest revision tested](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/kernels/src/kernels/_internals/cli/benchmark.py#L510-L520) we observed

```text
shared True
independent rejected
correct True
```

## Expected behavior

Reject the two incorrect outputs, `shared` and `independent`. Accept `correct`. All three cases use the same dtype and tolerance.

## Environment

- Hugging Face Kernels 0.19.1, `34d890fc3738c1c09389ac7e5efda1028fea4cb8`, `9bdc15b8d2241274351e3ee71bf079146cea993c`, `9f1bae569e546733c50e822c883962b1c8e71ba3`, `0727dcb904951f6f736bb5aea66dc2dbdd69af29`, `4bba8ae1dcd4aa65b15bd0e154690f50476e1b01` and `8d5cd42b5e41fb35607737fe3f4a7df6df57f59b`
- CPython 3.12.14, Ubuntu 24.04.5 LTS, aarch64
- PyTorch `2.14.1+cpu` and `2.14.1+cu130` for the snippet
- Separately reproduced with the unmodified CLI on CPU and NVIDIA GB10, PyTorch `2.14.1+cu130` on the GPU, CUDA 13.0

## Additional context

The runner calls `verify_rows` before reading `instance.out` for comparison. By then both names can point at the corrected data. A partially overlapping view or a reassignment of `self.out` can also hide an error.

Would you accept saving a detached copy of the eager result before any reference call? In local tests this caught the shared-buffer error and preserved both controls. This adds one temporary output and a synchronization outside the timing loops. The existing tolerance and timing loops can stay unchanged.

The [two-element CLI example](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/389a62e6974db1d15c7ef23f5626a5a431d3efee/docs/verify-buffer) also exercises the real loader offline with the three controls. It requires no model weights or kernel build.

AI assistance was used to investigate the issue and test a local fix. A focused reproduction prompt is “Reproduce a false pass in Hugging Face Kernels when a reference overwrites or replaces the benchmark output. Test the shared, independent and correct cases first. Save the actual output before the reference runs, keeping the default tolerance and all copies outside timed loops.”
