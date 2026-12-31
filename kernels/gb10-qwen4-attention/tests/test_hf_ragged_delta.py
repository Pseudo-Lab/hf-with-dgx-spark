"""Audit live output words, final cache and mixed row geometry in both graphs."""

import importlib.util
from pathlib import Path

import pytest
import torch

MODES = ("serial", "rows", "start", "padded", "skip", "flat")


def workload():
    script = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_ragged_delta", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen4RaggedDelta


def test_schema():
    job = workload()
    assert job.cuda_graph and job.bitwise_verification
    assert list(job.lengths) == ["front4", "mixed8", "one8", "two8", "mixed16"]
    for name, sizes in job.lengths.items():
        assert all(33 <= v <= 128 for v in sizes)
        for prefix in ("setup", "benchmark", "verify"):
            for mode in MODES:
                assert callable(getattr(job, f"{prefix}_{mode}_{name}"))
    words = torch.tensor([1.0, 0.0, 1.0])
    with pytest.raises(RuntimeError, match="bit mismatch"):
        job.compare(words, torch.tensor([1.0, -0.0, 1.0]))


@pytest.mark.parametrize("group", ["front4", "mixed8", "one8", "two8", "mixed16"])
@torch.inference_mode()
def test_replay(gb10, kernel, monkeypatch, group):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        m = kernel.membership
        dev = torch.device("cuda", torch.cuda.current_device())
        functions = m._loaded(dev)
        names = (
            "prefill_rates_rows",
            "fused_delta_prepare",
            "delta_scan_rows",
            "delta_scan_start",
            "delta_scan_flat",
        )
        watch = {int(functions[k]): k for k in names}
        calls = []
        launch = m._launch

        def trace(f, blocks, threads, *args, **kw):
            if int(f) in watch:
                calls.append(
                    (watch[int(f)], blocks, threads, kw["rows"], kw["control"])
                )
            return launch(f, blocks, threads, *args, **kw)

        monkeypatch.setattr(m, "_launch", trace)
        metadata = []
        for mode in MODES:
            job = workload()()
            job.device = dev
            job.kernel = kernel
            case = mode + "_" + group
            getattr(job, "setup_" + case)()
            metadata.append(job.params)
            gold = job.reference()
            assert job.params == metadata[0]
            n, r, c = sum(job.sizes), len(job.sizes), job.count
            assert job.params["tokens"] == n and job.params["rows"] == r
            assert c == job.params["chunks"] == sum((s + 63) // 64 for s in job.sizes)
            assert gold.numel() == n * 4096 + r * 524288
            assert all(
                len(bytes.fromhex(job.params[k])) == 32
                for k in ("input_sha256", "reference_sha256")
            )
            a, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            calls.clear()
            with torch.cuda.graph(a, stream=side):
                getattr(job, "benchmark_" + case)()
            with torch.cuda.graph(b, stream=side):
                ref = getattr(job, "verify_" + case)()
            assert calls == (
                []
                if mode == "serial"
                else [
                    ("prefill_rates_rows", 8, 256, r, (c << 32) | n),
                    ("fused_delta_prepare", 32, 256, c, 64),
                    (
                        "delta_scan_"
                        + {"padded": "rows", "skip": "start"}.get(mode, mode),
                        128,
                        128,
                        r,
                        (n << 32) | c if mode == "flat" else c,
                    ),
                ]
            )
            for i in range(3):
                if i:
                    job.t[job.offsets[-1], 4096:].normal_()
                job.out.fill_(float("nan"))
                ref.fill_(float("nan"))
                a.replay()
                before = job.out.clone()
                b.replay()
                job.compare(before, ref)
                job.compare(job.out, ref)
                if i:
                    assert not torch.equal(ref, gold)
                else:
                    job.compare(job.out, gold)
                for j in (0, -1):
                    job.out.view(torch.int32)[j].bitwise_xor_(1)
                    with pytest.raises(RuntimeError, match="bit mismatch"):
                        job.compare(job.out, ref)
                    a.replay()
                    job.compare(job.out, ref)
            del job, gold, ref, a, b, before
    torch.cuda.current_stream().wait_stream(side)
