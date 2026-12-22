"""A single row with no reference."""

import torch
from kernels.benchmark import Benchmark


class Panel(Benchmark):
    def setup(self):
        self.x = torch.ones(1, device=self.device)
        self.params = {"rows": 1}

    def benchmark_rows(self):
        self.out = self.kernel.apply(self.x)
