"""Check the public benchmark surface on CPU, including integer tolerance traps."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="module")
def bench():
    path = Path(__file__).resolve().parents[1] / "benchmarks/benchmark.py"
    spec = importlib.util.spec_from_file_location("draft_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_exact_indices(bench, dtype):
    ids = torch.tensor([[200000, 200001]], dtype=dtype)
    assert torch.allclose(ids, ids.flip(-1), atol=1e-2)
    assert not bench._same_storage_bits(ids, ids.flip(-1))
    assert not bench._same_storage_bits(ids, ids.flatten())
    assert not bench._same_storage_bits(ids, ids.double())
    assert bench._same_storage_bits(ids, ids.clone())


def test_bf16_bits(bench):
    scores = torch.tensor([[0.0, -0.0, torch.nan, -torch.inf]], dtype=torch.bfloat16)
    assert bench._same_storage_bits(scores, scores.clone())
    assert not bench._same_storage_bits(scores[:, :1], scores[:, 1:2])


def test_complete_workload_set(bench):
    expected = {
        (rows, phase)
        for rows in (248320, 72480, 39840, 23488, 15296)
        for phase in ("projection", "select", "path")
    }
    expected.update((248320, k) for k in ("tie", "zero", "nan"))
    key = bench.Shortlist
    for step in ("setup", "benchmark", "verify"):
        prefix = step + "_"
        cases = {k[len(prefix) :] for k in dir(key) if k.startswith(prefix)}
        assert cases == {f"{phase}_{rows}" for rows, phase in expected}
    out = []
    sample = key()
    sample._setup = lambda rows, phase: out.append((rows, phase))
    for rows, phase in sorted(expected):
        getattr(sample, f"setup_{phase}_{rows}")()
    assert out == sorted(expected)
    assert sample.bitwise_verification and sample.cuda_graph


def test_dflux_output_workloads(bench):
    cls = bench.DFluxOutput
    assert cls.bitwise_verification and cls.cuda_graph
    case = cls()
    bits = []
    case._setup = bits.append
    for name in ("w4", "w8"):
        getattr(case, "setup_" + name)()
        assert getattr(cls, "benchmark_" + name) is cls._run
        assert getattr(cls, "verify_" + name) is cls._unpacked
    assert bits == [4, 8]


@pytest.mark.kernels_ci
@pytest.mark.parametrize("bits", (4, 8))
def test_dflux_changed_inputs(bench, gpu, bits):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.inference_mode():
        item = bench.DFluxOutput()
        item.kernel = gpu
        item.device = "cuda"
        getattr(item, f"setup_w{bits}")()
        assert item.params == {"positions": 8, "k": 4096, "n": 2048, "bits": bits}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = getattr(item, f"benchmark_w{bits}")()
        for i in range(12):
            if i:
                item.x.normal_()
                item.x[i % 8].fill_(-0.0)
            output.fill_(torch.nan)
            graph.replay()
            ref = getattr(item, f"verify_w{bits}")()
            assert ref.shape == output.shape == (8, 2048)
            assert bench._same_storage_bits(ref, output)
    torch.cuda.current_stream().wait_stream(stream)
