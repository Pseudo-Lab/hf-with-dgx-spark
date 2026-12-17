"""Changing masks, nonfinite marker writes and raw BF16 comparisons for HF QSA."""

import importlib.util
from pathlib import Path

import pytest
import torch


def workload():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_sparse", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Qwen4SparsePrefill


def test_signed_zero_words():
    cls = workload()
    x = torch.tensor([[0.0, 1.0], [-0.0, -1.0]], dtype=torch.bfloat16).T
    cls.compare(x, x.contiguous())
    assert cls.digest(x) == cls.digest(x.contiguous()) != cls.digest(x + 0.0)
    for bad in (x + 0.0, x[:1], x.float()):
        with pytest.raises(RuntimeError, match="bit mismatch"):
            cls.compare(x, bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA replay")
@pytest.mark.parametrize("kind,n", [("tiny", 2176), ("random", 4096), ("blocks", 8185)])
@pytest.mark.parametrize("path", ["plain", "prefetch", "sparse"])
@torch.inference_mode()
def test_two_independent_graphs(kernel, gb10, kind, n, path):
    cls = workload()
    assert cls.cuda_graph and cls.bitwise_verification
    job = cls()
    job.kernel = kernel
    job.device = torch.device("cuda")
    key = f"{kind}_{path}"
    launch = getattr(job, "benchmark_" + key)
    verify = getattr(job, "verify_" + key)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        getattr(job, "setup_" + key)()
        p = job.params
        assert p["tokens"] == n
        assert p["symbol"] == ("attend" if path == "plain" else "attend_" + path)
        assert p["inputs_sha256"] == cls.digest(*job.args)
        assert p["reference_sha256"] == cls.digest(job.out)
        if kind == "tiny":
            assert p["last_tile_negative_zeros"] == 132546
        graph, oracle = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        verify()
        with torch.cuda.graph(oracle, stream=stream):
            expected = verify()
        q, k, v, mask = job.args
        for turn in range(3):
            if turn == 1:
                # An all-live causal mask after seeing empty panels.
                k.neg_()
                v.neg_()
                mask.fill_(-1)
            if turn == 2:
                # Only one group survives. Include negative zero in V.
                mask.zero_()
                mask[:, 0] = 1
                q.zero_()
                v[..., ::4] = -0.0
            job.out.fill_(float("nan"))
            expected.fill_(float("nan"))
            oracle.replay()
            graph.replay()
            cls.compare(job.out, expected)
            cls.compare(job.out, verify())
            if turn == 0:
                assert p["reference_sha256"] == cls.digest(job.out)
            else:
                assert p["reference_sha256"] != cls.digest(job.out)
        job.out.view(torch.int16)[0, 0, 0, 0].bitwise_xor_(1)
        with pytest.raises(RuntimeError, match="bit mismatch"):
            cls.compare(job.out, verify())
    torch.cuda.current_stream().wait_stream(stream)
