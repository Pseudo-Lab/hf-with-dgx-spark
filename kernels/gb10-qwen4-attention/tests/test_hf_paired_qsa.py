"""Run both precise QSA schedules under the Hugging Face benchmark contract."""

import importlib.util
from pathlib import Path

import pytest
import torch


def benchmark():
    p = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_paired_qsa", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen4PairedQSA


def test_fields():
    cls = benchmark()
    assert cls.bitwise_verification and cls.cuda_graph
    assert cls.lengths == (128, 1024, 2049, 4111, 6144, 8192, 16422, 32768)
    z = torch.zeros(3, 2, dtype=torch.bfloat16)
    cls.compare(z, z.clone())
    b = z.clone()
    b[0, 0] = -0.0
    for x in (z, z.flatten(), z.float(), z[1:], b):
        with pytest.raises(RuntimeError, match="bit mismatch"):
            cls.compare(x, z)
    for n, paired in ((128, 1), (1, True), (128.0, False)):
        with pytest.raises(ValueError):
            cls().prepare(n, paired)


@pytest.mark.parametrize("n", [128, 1024, 2049, 4111, 6144, 8192, 16422, 32768])
@torch.inference_mode()
def test_both(kernel, gb10, monkeypatch, n):
    cls = benchmark()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        a, b = cls(), cls()
        rng = torch.cuda.get_rng_state()
        for task, tag, device in [
            (a, "single", torch.device("cuda")),
            (b, "pair", torch.device("cuda", torch.cuda.current_device())),
        ]:
            task.kernel = kernel
            task.device = device
            getattr(task, "setup_" + tag + str(n))()
            assert task.params["capacity"] == 32768 and task.params["keys"] == n
            assert task.params["tile_launches"] == (2 if task is b else 16)
            assert task.params["output_elements"] == task.out.numel() == 65536
            assert task.params["grid_pairs"] == (8 if task is b else 0)
        assert len(a.params["input_sha256"]) == 64
        assert a.params["input_sha256"] == b.params["input_sha256"]
        assert torch.equal(rng, torch.cuda.get_rng_state())
        cls.compare(a.out, b.out)
        mod = kernel.causal.suffix.membership
        funcs = b.f
        original = mod._launch
        seen = []

        def trace(fn, ctas, threads, *ptrs, **kw):
            seen.append((int(fn), ctas, threads, len(ptrs), kw))
            return original(fn, ctas, threads, *ptrs, **kw)

        monkeypatch.setattr(mod, "_launch", trace)
        g, h = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            getattr(b, "benchmark_pair" + str(n))()
        assert seen == [
            (
                int(funcs[name]),
                8,
                128,
                count,
                {"rows": 2, "planes": 64, "control": 32768},
            )
            for name, count in (("query_pairs", 7), ("value_pairs", 8))
        ]
        seen.clear()
        with torch.cuda.graph(h, stream=stream):
            ref = getattr(b, "verify_pair" + str(n))()
        assert len(seen) == 16
        assert all(
            t[0] == int(funcs["query_tiles" if i % 2 == 0 else "value_tiles"])
            for i, t in enumerate(seen)
        )
        for i in range(3):
            if i == 1:
                b.inputs[0][0].neg_()
            if i == 2:
                b.inputs[2][:, :, ::3].neg_()
            ref.fill_(torch.nan)
            b.out.fill_(torch.nan)
            g.replay()
            h.replay()
            cls.compare(b.out, ref)
            assert torch.isfinite(b.out).all()
            if i == 0:
                cls.compare(b.out, a.out)
    torch.cuda.current_stream().wait_stream(stream)
