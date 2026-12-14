"""Single-token Qwen4 gate/up projection on eight selected experts."""

import torch
from kernels.benchmark import Benchmark


class RoutedProjection(Benchmark):
    seed = 919

    def inputs(self, bits):
        def random(*shape):
            return torch.randn(*shape, device=self.device, dtype=torch.bfloat16)

        raw = random(8, 1024, 2048)
        self.labels = torch.arange(7, -1, -1, device=self.device)
        self.x = random(1, 2048)
        self.w = (
            self.kernel.lossless.encode(raw)
            if bits == 12
            else self.kernel.pack(raw, bits, group=64, compact=True)
        )
        self.ref = (raw if bits == 12 else self.w.reference())[self.labels]

    def setup_lossless(self):
        self.inputs(12)

    def setup_w3(self):
        self.inputs(3)

    def setup_w4(self):
        self.inputs(4)

    @torch.inference_mode()
    def benchmark_lossless(self):
        self.out = self.kernel.kernels.project(self.x, self.w, self.labels)

    @torch.inference_mode()
    def verify_lossless(self):
        expected = torch.bmm(self.ref, self.x.expand(8, -1).unsqueeze(2)).squeeze(2)
        if not torch.equal(expected.view(torch.int16), self.out.view(torch.int16)):
            raise RuntimeError("BF16 projection mismatch")
        return expected

    benchmark_w3 = benchmark_w4 = benchmark_lossless
    verify_w3 = verify_w4 = verify_lossless
