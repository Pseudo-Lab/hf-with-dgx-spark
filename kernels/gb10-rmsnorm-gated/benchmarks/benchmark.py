"""Hub workloads and a local GB10 runner with raw, paired latency samples."""

import torch
from kernels.benchmark import Benchmark


class Qwen4GatedNorm(Benchmark):
    seed = 42

    def inputs(self, tokens):
        self.x = torch.randn(tokens * 32, 128, device=self.device, dtype=torch.bfloat16)
        self.g = torch.randn_like(self.x)
        self.w = torch.ones_like(self.x[0])

    def setup_decode(self):
        self.inputs(1)

    def setup_prefill(self):
        self.inputs(256)

    def benchmark_decode(self):
        self.out = self.kernel.rms_norm_gated(self.x, self.g, self.w)

    def verify_decode(self):
        xf = self.x.float()
        norm = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)
        return (self.w * norm.to(self.x.dtype) * self.g.float().sigmoid()).to(
            self.x.dtype
        )

    benchmark_prefill = benchmark_decode
    verify_prefill = verify_decode
