"""Test a graph-ready workload whose eager reference reads CUDA offsets on the host."""

from pathlib import Path
from runpy import run_path

from kernels.benchmark import Benchmark

expert = run_path(str(Path(__file__).with_name("original.py")))["_ExpertPrefill"]


class StagedOnly(expert, Benchmark):
    """Keep the real pre-timing bit checks and count calls by the CLI."""

    cuda_graph = True

    def setup_p8195(self):
        self.prepare(8195, True)

    def setup_p16676(self):
        self.prepare(16676, True)

    def compared(self):
        self.params["cli_verifications"] = self.params.get("cli_verifications", 0) + 1
        return self.reference()

    benchmark_p8195 = expert.invoke
    verify_p8195 = compared
    benchmark_p16676 = expert.invoke
    verify_p16676 = compared
