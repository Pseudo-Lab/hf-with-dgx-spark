"""Byte checks and independent QSA graph replay for the HF benchmark."""

import importlib.util
from pathlib import Path

import pytest
import torch


def workload():
    script = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_qsa", script)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.Qwen4GroupedQSA


def test_fields():
    cls = workload()
    y = torch.zeros(32, 1, 16, 256, dtype=torch.bfloat16)
    cls.compare(y, y.clone())
    a = y.clone()
    a[-1, -1, -1, -1] = -0.0
    for bad in (y, a, y.view(torch.int16), y[:8]):
        with pytest.raises(RuntimeError, match="bit mismatch"):
            cls.compare(y, bad)
    for n in (128, 384, 640, 1600, 0):
        lengths = cls.lengths(n)
        assert (
            len(set(lengths)) == len(lengths) == 32
            and 1 <= min(lengths) <= max(lengths) <= 2048
        )


@pytest.mark.parametrize(
    "case",
    [
        "early_parts",
        "early_group",
        "early_rust",
        "middle_parts",
        "middle_group",
        "middle_rust",
        "late_parts",
        "late_group",
        "late_rust",
        "deep_parts",
        "deep_group",
        "deep_rust",
        "edges_parts",
        "edges_group",
        "edges_rust",
    ],
)
@torch.inference_mode()
def test_replay(gb10, kernel, case, monkeypatch):
    job = workload()()
    job.device = torch.device("cuda", torch.cuda.current_device())
    job.kernel = kernel
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        getattr(job, "setup_" + case)()
        assert job.params["slots"] == 32
        assert job.params["rust"] is case.endswith("_rust")
        assert job.params["rows"] == (8 if case.endswith("_parts") else 32)
        assert len(job.params["input_sha256"]) == 64
        expected = job.reference()
        gemm = kernel.membership
        launch = gemm._launch
        symbol = gemm._loaded(job.device)["group_value"]
        calls = []

        def probe(fn, blocks, threads, *args, **kw):
            if int(fn) == int(symbol):
                calls.append((blocks, threads, len(args), kw["rows"], kw["planes"]))
            return launch(fn, blocks, threads, *args, **kw)

        monkeypatch.setattr(gemm, "_launch", probe)
        a, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(a, stream=side):
            getattr(job, "benchmark_" + case)()
        with torch.cuda.graph(b, stream=side):
            ref = getattr(job, "verify_" + case)()
        assert calls == ([(4, 64, 6, 32, 2)] if case.endswith("_rust") else [])
        for i in range(3):
            if i:
                job.q.normal_()
            job.out.fill_(float("nan"))
            ref.fill_(float("nan"))
            a.replay()
            snapshot = job.out.clone()
            b.replay()
            assert torch.equal(snapshot.view(torch.int16), job.out.view(torch.int16))
            assert torch.isfinite(job.out).all()
            job.compare(job.out, ref)
            if not i:
                job.compare(job.out, expected)
            else:
                assert not torch.equal(expected, job.out)
            job.out.view(torch.int16)[-1, -1, -1, -1].bitwise_xor_(1)
            with pytest.raises(RuntimeError, match="bit mismatch"):
                job.compare(job.out, ref)
            a.replay()
            job.compare(job.out, ref)
    torch.cuda.current_stream().wait_stream(side)
