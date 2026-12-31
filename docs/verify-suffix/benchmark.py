"""CPU-only check for accidental selection of the wrong setup and reference."""

import sys

import torch
from kernels.benchmark import Benchmark


class Probe(Benchmark):
    def prepare(self, rows):
        self.x = torch.ones(rows, device=self.device)
        self.params = {"rows": rows}
        print(f"Probe rows={rows}", file=sys.stderr)

    def setup_decode(self):
        self.prepare(1)

    def setup_benchmark_decode(self):
        self.prepare(8)

    def benchmark_decode(self):
        self.out = self.kernel.apply(self.x)

    def benchmark_benchmark_decode(self):
        self.out = self.kernel.apply(self.x)
        self.out[7:] += 1

    def verify_decode(self):
        return self.x * self.x

    verify_benchmark_decode = verify_decode
