"""Exercise both DeltaNet outputs across changing graph inputs and invalid bits."""

import importlib.util
from pathlib import Path

import pytest
import torch


def workload(name="Qwen4DeltaScan"):
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_scan", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, name)


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_exact_words(dt):
    cls = workload()
    x = torch.tensor([0.0, -0.0, 1.0], dtype=dt)
    cls.same(x, x.clone(), dt)
    for bad in (x.abs(), x[1:], x.double()):
        with pytest.raises(RuntimeError, match="bit mismatch"):
            cls.same(x, bad, dt)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA replay")
@pytest.mark.parametrize("label", ["short", "partial", "long"])
@torch.inference_mode()
def test_delta_replay(kernel, gb10, label):
    cls = workload()
    assert cls.bitwise_verification and cls.cuda_graph
    job = cls()
    job.kernel = kernel
    job.device = torch.device("cuda")
    launch = getattr(job, "benchmark_" + label)
    verify = getattr(job, "verify_" + label)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.manual_seed(cls.seed)
        getattr(job, "setup_" + label)()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        for step in range(3):
            if step == 1:
                job.args[1].neg_()
                job.args[6].mul_(0.375)
            if step == 2:
                job.args[0].zero_()
                job.args[2].mul_(0.5)
                job.args[5].zero_()
            job.out.fill_(float("nan"))
            job.final.fill_(float("nan"))
            graph.replay()
            cls.same(job.out, verify(), torch.bfloat16)
            ref, state = kernel.integration.prefill._loop(*job.args)
            cls.same(job.out, ref, torch.bfloat16)
            cls.same(job.final, state, torch.float32)
        job.final.view(torch.int32).flatten()[0].bitwise_xor_(1)
        # A reference run must not inspect the other graph's output.
        cls.same(job.out, verify(), torch.bfloat16)
        with pytest.raises(RuntimeError, match="bit mismatch"):
            cls.same(job.final, state, torch.float32)
        # Exercise the exact capture order used by the development CLI.
        graph_b = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_b, stream=stream):
            launch()
        verify()
        graph_ref = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_ref, stream=stream):
            check = verify()
        graph_ref.replay()
        graph_b.replay()
        cls.same(job.out, check, torch.bfloat16)
        cls.same(job.final, state, torch.float32)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA replay")
@pytest.mark.parametrize("n", [256, 1025, 8154])
@torch.inference_mode()
def test_schedule_replay(kernel, gb10, n):
    cls = workload("Qwen4DeltaHeadOrder")
    assert cls.bitwise_verification and cls.cuda_graph
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    records = []
    with torch.cuda.stream(stream):
        for suffix, name in (("slice", "delta_scan"), ("heads", "delta_scan_heads")):
            torch.manual_seed(cls.seed)
            job = cls()
            job.kernel = kernel
            job.device = torch.device("cuda")
            label = f"p{n}_{suffix}"
            getattr(job, "setup_" + label)()
            assert job.params["symbol"] == name and job.params["tokens"] == n
            records.append({k: v for k, v in job.params.items() if k != "symbol"})
            fn = getattr(job, "benchmark_" + label)
            verify = getattr(job, "verify_" + label)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                fn()
            with kernel.rust_scan(head_first=suffix == "slice"):
                # A previously captured schedule does not change with the scope.
                for update in (False, True):
                    if update:
                        job.args[1].neg_()
                        job.args[6].mul_(0.25)
                        job.args[5][:, 0].zero_()
                    job.out.fill_(float("nan"))
                    job.final.fill_(float("nan"))
                    graph.replay()
                    cls.same(job.out, verify(), torch.bfloat16)
                    a, b = kernel.integration.prefill._loop(*job.args)
                    cls.same(job.out, a, torch.bfloat16)
                    cls.same(job.final, b, torch.float32)
                    job.final.view(torch.int32).flatten()[-1].bitwise_xor_(1)
                    with pytest.raises(RuntimeError, match="bit mismatch"):
                        cls.same(job.final, b, torch.float32)
        assert records[0] == records[1]
    torch.cuda.current_stream().wait_stream(stream)
