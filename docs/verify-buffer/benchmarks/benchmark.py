"""A deliberately wrong output that the reference can overwrite."""

import os

import torch
from kernels.benchmark import Benchmark


class Rows(Benchmark):
    def setup(self):
        self.case = os.getenv("DEMO_CASE", "shared")
        if self.case not in {"shared", "independent", "correct"}:
            raise ValueError("Use shared, independent or correct")
        self.out = torch.empty(2, device=self.device)

    def benchmark_rows(self):
        self.kernel.write(self.out, self.case == "correct")

    def verify_rows(self):
        if self.case == "independent":
            return torch.ones_like(self.out)
        return self.out.fill_(1)
