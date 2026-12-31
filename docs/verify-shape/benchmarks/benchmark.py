"""Test the CLI with an omitted batch row, squeezed batch and empty result."""

import os

import torch
from kernels.benchmark import Benchmark


class Shape(Benchmark):
    def setup(self):
        case = os.getenv("SHAPE_CASE", "missing")
        if case not in ("missing", "squeeze", "empty", "different", "correct", "close"):
            raise ValueError("Unknown test case")
        self.params = {"case": case, "cols": 4}
        n = 2 if case in ("missing", "different", "correct", "close") else 1
        self.x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], device=self.device).repeat(n, 1)
        if case == "different":
            self.x[1, 0] = 7
        if case == "empty":
            self.out = self.x.new_empty((0, 4))
        elif case == "squeeze":
            self.out = self.x.new_empty((4,))
        elif case in ("correct", "close"):
            self.out = self.x.new_empty((4, 2)).T
        else:
            self.out = self.x.new_empty((1, 4))
        self.case = case

    def benchmark_copy(self):
        self.kernel.copy_rows(self.x, self.out, self.case == "close")

    def verify_copy(self):
        return self.x.clone()
