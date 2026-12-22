"""Two rows with an independent reference."""

import torch
from kernels.benchmark import Benchmark


class Panel(Benchmark):
    def setup(self):
        self.x = torch.ones(2, device=self.device)
        self.params = {"rows": 2}

    def benchmark_rows(self):
        self.out = self.kernel.apply(self.x)

    def verify_rows(self):
        return self.x * self.x
