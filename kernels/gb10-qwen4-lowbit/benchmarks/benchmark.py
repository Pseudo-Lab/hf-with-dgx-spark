"""Single-token Qwen4 gate/up projection on eight selected experts."""

import importlib

import torch
from kernels.benchmark import Benchmark


class RoutedProjection(Benchmark):
    bitwise_verification = True
    seed = 919

    @torch.inference_mode()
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

        self._check(self.benchmark_lossless)

    def _check(self, run):
        run()
        ref = self.verify_lossless()
        if self.out.dtype != ref.dtype or not torch.equal(
            ref.view(torch.int16), self.out.view(torch.int16)
        ):
            raise RuntimeError("BF16 projection mismatch")

    @torch.inference_mode()
    def setup_rust_exponents(self):
        # A full table uses the same no-host-read route as the real model.
        # Avoid the high exact-zero frequency of randn(dtype=bfloat16).
        raw = torch.randn(256, 1024, 2048, device=self.device).mul_(0.015625).bfloat16()
        self.x = torch.randn(1, 2048, device=self.device, dtype=raw.dtype)
        self.labels = torch.arange(7, -1, -1, device=self.device)
        binding = self.kernel.front.qualify(raw.device)
        if binding is None:
            raise RuntimeError("GB10 PTX unavailable")
        exponent = importlib.import_module(self.kernel.__name__ + ".exponent")
        self.w = exponent.Exponents(raw, binding)
        self.ref = raw[self.labels]
        self._check(self.benchmark_rust_exponents)

    @torch.inference_mode()
    def benchmark_rust_exponents(self):
        self.out = self.w.project(self.x, self.labels)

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
        return torch.bmm(self.ref, self.x.expand(8, -1).unsqueeze(2)).squeeze(2)

    benchmark_w3 = benchmark_w4 = benchmark_lossless
    verify_w3 = verify_w4 = verify_rust_exponents = verify_lossless
