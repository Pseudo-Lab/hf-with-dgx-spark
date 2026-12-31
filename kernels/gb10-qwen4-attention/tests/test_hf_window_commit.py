"""Check repeated HF graph capture, partial commits and output freshness."""

import importlib.util
from pathlib import Path

import pytest
import torch


def workload():
    p = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("hf_window_commit", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen4WindowCommit


def test_schedule():
    cls = workload()
    assert set(cls.takes) == {"w3_c4", "w3_c8", "bf16_c4", "bf16_c8"}
    for key, sequence in cls.takes.items():
        n = 8 if key.endswith("4") else 4
        assert len(sequence) == 10 and max(sequence) == n and 1 <= min(sequence) < n
        for k in ("", "_buffered"):
            for method in ("setup", "benchmark", "verify"):
                assert callable(getattr(cls, method + "_" + key + k))


@pytest.mark.parametrize("case", ["w3_c4", "w3_c8", "bf16_c4", "bf16_c8"])
@torch.inference_mode()
def test_graph_and_inputs(gb10, kernel, case):
    cls = workload()
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        jobs = []
        for buffered in (False, True):
            key = case + ("_buffered" if buffered else "")
            job = cls()
            job.kernel, job.device = kernel, device
            torch.manual_seed(job.seed)
            getattr(job, "setup_" + key)()
            assert job.out.data_ptr() != job.ref.data_ptr()
            assert job.out.nbytes == job.y.nbytes + job.state.nbytes
            assert job.params["takes"] == list(cls.takes[case])
            graphs = [torch.cuda.CUDAGraph() for _ in range(2)]
            with torch.cuda.graph(graphs[0], stream=stream):
                getattr(job, "benchmark_" + key)()
            with torch.cuda.graph(graphs[1], stream=stream):
                assert getattr(job, "verify_" + key)() is job.ref
            jobs.append((job, graphs))
        a, b = [job for job, _ in jobs]
        assert a.params["input_sha256"] == b.params["input_sha256"]
        previous = None
        for _ in range(3):
            a.start.normal_()
            a.x.normal_()
            a.ab.normal_()
            b.start.copy_(a.start)
            b.x.copy_(a.x)
            b.ab.copy_(a.ab)
            for job, graphs in jobs:
                job.out.fill_(0x5F)
                job.ref.fill_(0xE2)
                for graph in graphs:
                    graph.replay()
                assert torch.equal(job.out, job.ref)
            assert torch.equal(a.out, b.out)
            if previous is not None:
                assert not torch.equal(a.out, previous)
            previous = a.out.clone()
    torch.cuda.current_stream().wait_stream(stream)
