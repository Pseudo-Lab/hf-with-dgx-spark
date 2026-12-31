"""A two-element reproduction of the signed-zero error in masked attention."""

import os

import torch
from kernels.benchmark import Benchmark


class SignedZero(Benchmark):
    bitwise_verification = True

    def setup(self):
        self.case = os.environ.get("ZERO_CASE", "omitted")
        self.x = torch.full(
            (2,),
            -torch.finfo(torch.float32).tiny,
            dtype=torch.float32,
            device=self.device,
        )
        self.params = {"case": self.case}

    def benchmark_masked(self):
        self.out = self.kernel.normalize(self.x, self.case)

    def verify_masked(self):
        return torch.tensor([0.0, -0.0], dtype=torch.bfloat16, device=self.device)
