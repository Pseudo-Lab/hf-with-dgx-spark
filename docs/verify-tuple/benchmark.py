"""Two outputs from the actual GB10 DeltaNet scan, with optional fault injection."""

import os
from pathlib import Path
from runpy import run_path

import torch
from kernels.benchmark import Benchmark

Inputs = run_path(str(Path(__file__).with_name("original.py")))["_DeltaInput"]


class SequenceAndState(Inputs, Benchmark):
    """Show which state errors the CLI catches after ordinary setup succeeds."""

    def setup_scan(self):
        self.case = os.environ.get("GB10_STATE_CHECK", "good")
        if self.case not in {
            "good",
            "long",
            "wrong",
            "hidden",
            "alias",
            "bit",
            "missing",
        }:
            raise ValueError("Unknown case")
        self.inputs(
            32257 if self.case == "long" else 1025, head_first=True, fingerprint=True
        )
        self.params["case"] = self.case

    @torch.inference_mode()
    def benchmark_scan(self):
        self.launch()
        if self.case in {"hidden", "wrong", "alias"}:
            self.final[0, -1, -1, -1].add_(1.0)
        elif self.case == "bit":
            self.final.view(torch.int32)[0, -1, -1, -1].bitwise_xor_(1)
        if self.case != "hidden":
            self.out = (self.out, self.final)

    @torch.inference_mode()
    def verify_scan(self):
        y, state = self.kernel.chunk_scan.scan(*self.args)
        if self.case == "hidden":
            return y
        if self.case == "missing":
            return (y,)
        if self.case == "alias":
            self.final.copy_(state)
            return y, self.final
        return y, state
