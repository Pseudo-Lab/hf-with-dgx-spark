"""Check the one-launch path, then time it with the HF benchmark CLI."""

import torch
from kernels.benchmark import Benchmark


class Qwen4GB10GatedNorm(Benchmark):
    bitwise_verification = True
    seed = 42

    def inputs(self, tokens):
        self.x = torch.randn(tokens * 32, 128, device=self.device, dtype=torch.bfloat16)
        self.g = torch.randn_like(self.x)
        self.w = torch.randn_like(self.x[0])
        if self.kernel.single._plan(self.x.device) is None:
            raise RuntimeError("The GB10 single-launch implementation is unavailable")
        self.benchmark_decode()
        ref = self.verify_decode()
        if self.out.dtype != ref.dtype or not torch.equal(
            self.out.view(torch.int16), ref.view(torch.int16)
        ):
            raise RuntimeError("BF16 gated RMSNorm mismatch")

    def setup_decode(self):
        self.inputs(1)

    def setup_prefill(self):
        self.inputs(256)

    def benchmark_decode(self):
        self.out = self.kernel.rms_norm_gated_gb10(self.x, self.g, self.w)

    def verify_decode(self):
        xf = self.x.float()
        norm = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)
        return (self.w * norm.to(self.x.dtype) * self.g.float().sigmoid()).to(
            self.x.dtype
        )

    benchmark_prefill = benchmark_decode
    verify_prefill = verify_decode
