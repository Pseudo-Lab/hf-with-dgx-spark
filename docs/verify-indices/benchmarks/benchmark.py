"""Artificial ordering bug at Qwen4 vocabulary indices. No model or weights."""

import os

import torch
from kernels.benchmark import Benchmark


class Indices(Benchmark):
    seed = 741

    def setup(self):
        self.case = os.getenv("INDEX_CASE", "swap")
        if self.case not in {"swap", "outside", "small", "correct"}:
            raise ValueError("Choose swap, outside, small or correct")
        offset = 0 if self.case == "small" else 200000
        self.scores = torch.zeros((1, 248320), device=self.device, dtype=torch.bfloat16)
        self.scores[0, offset : offset + 128] = torch.arange(1, 129, device=self.device)
        if offset:
            self.scores[0, offset - 1] = 0.5
        self.params = {"case": self.case, "rows": 248320}

    def benchmark_ids(self):
        self.out = self.kernel.indices(self.scores, self.case)

    def verify_ids(self):
        return self.scores.topk(128, dim=-1, sorted=False).indices
