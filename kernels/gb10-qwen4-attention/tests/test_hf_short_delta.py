"""Check short DeltaNet cumsums and both returned tensors after graph replay."""

import importlib.util
from pathlib import Path

import pytest
import torch


def workload():
    script = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_short_delta", script)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.Qwen4ShortDelta


def test_fields():
    cls = workload()
    y = torch.zeros(4, dtype=torch.float32)
    cls.compare(y, y.clone())
    signed = y.clone()
    signed[-1] = -0.0
    for alternative in (y, signed, y.half(), y[:3], y.view(2, 2)):
        with pytest.raises(RuntimeError, match="bit mismatch"):
            cls.compare(y, alternative)
    assert set(cls.lengths) == {"one8", "one16", "two8", "two16"}
    for name, ns in cls.lengths.items():
        assert len(ns) == (8 if name.endswith("8") else 16)
        assert (
            (33 <= min(ns) <= max(ns) <= 64)
            if name.startswith("one")
            else (65 <= min(ns) <= max(ns) <= 128)
        )


@pytest.mark.parametrize("case", ["one8", "one16", "two8", "two16"])
@torch.inference_mode()
def test_replay(gb10, kernel, case, monkeypatch):
    job = workload()()
    job.device = torch.device("cuda", torch.cuda.current_device())
    job.kernel = kernel
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        getattr(job, "setup_" + case)()
        gold = job.reference()
        meta = job.params
        assert gold.numel() == meta["output_words"]
        assert len(meta["input_sha256"]) == 64
        gemm = kernel.membership
        fn = gemm._loaded(job.device)
        watch = {
            int(fn[k]): k
            for k in ("prefill_rates", "fused_delta_prepare", "delta_scan")
        }
        calls = []
        launch = gemm._launch

        def trace(f, blocks, threads, *args, **kw):
            if int(f) in watch:
                calls.append(
                    [watch[int(f)], blocks, threads, kw["rows"], kw["control"]]
                )
            return launch(f, blocks, threads, *args, **kw)

        monkeypatch.setattr(gemm, "_launch", trace)
        a, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(a, stream=side):
            getattr(job, "benchmark_" + case)()
        with torch.cuda.graph(b, stream=side):
            ref = getattr(job, "verify_" + case)()
        w, n = job.width, meta["rows"]
        assert calls == [
            ["prefill_rates", w // 16, 256, n, meta["tokens"]],
            ["fused_delta_prepare", w // 2, 256, n, w],
            ["delta_scan", 128, 128, n, w],
        ]
        for i in range(3):
            if i:
                job.t[-1, 0, 4096:].normal_()
            job.out.fill_(float("nan"))
            ref.fill_(float("nan"))
            a.replay()
            before = job.out.clone()
            b.replay()
            job.compare(before, ref)
            job.compare(job.out, ref)
            if i:
                assert not torch.equal(gold, job.out)
            else:
                job.compare(gold, job.out)
            # Check an output word and a word in the final state separately.
            for idx in (0, -1):
                job.out.view(torch.int32)[idx].bitwise_xor_(1)
                with pytest.raises(RuntimeError, match="bit mismatch"):
                    job.compare(job.out, ref)
                a.replay()
                job.compare(job.out, ref)
    torch.cuda.current_stream().wait_stream(side)
