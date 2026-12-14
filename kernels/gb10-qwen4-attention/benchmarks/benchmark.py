"""One-query GQA at two Qwen4 cache lengths."""

import torch
from kernels.benchmark import Benchmark


class Qwen4DecodeAttention(Benchmark):
    seed = 741

    def inputs(self, n):
        def samples(*shape):
            return torch.randn(*shape, device=self.device, dtype=torch.bfloat16)

        self.q = samples(1, 16, 1, 256)
        self.k = samples(1, 2, n, 256)
        self.v = samples(1, 2, n, 256)
        self.mask = (torch.arange(n, device=self.device) % 3 == 0).view(1, 1, 1, n)

    def setup_short(self):
        self.inputs(49)

    def setup_long(self):
        self.inputs(4096)

    @torch.inference_mode()
    def benchmark_short(self):
        self.out = self.kernel.decode_attention(self.q, self.k, self.v, self.mask)

    @torch.inference_mode()
    def verify_short(self):
        return torch.nn.functional.scaled_dot_product_attention(
            self.q.view(1, 2, 8, 256), self.k, self.v, self.mask
        ).reshape_as(self.q)

    benchmark_long = benchmark_short
    verify_long = verify_short
