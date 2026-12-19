"""Run both lossless BF16 schedules under the Hugging Face benchmark contract."""

import importlib.util
from pathlib import Path

import pytest
import torch


def benchmark():
    p = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_linked_bf16", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen4LinkedBF16


def test_fields():
    cls = benchmark()
    assert cls.bitwise_verification and cls.cuda_graph
    assert cls.shapes == (
        ("joint", 2048, 12288, 32),
        ("query", 2048, 8192, 32),
        ("out", 4096, 2048, 16),
        ("vocab", 2048, 248320, 32),
    )
    z = torch.zeros(3, 2, dtype=torch.bfloat16)
    cls.compare(z, z.clone())
    b = z.clone()
    b[0, 0] = -0.0
    for x in (z, z.flatten(), z.float(), z[1:], b):
        with pytest.raises(RuntimeError, match="bit mismatch"):
            cls.compare(x, z)
    for part, linked in (("out", 1), ("ff", True), (128.0, False)):
        with pytest.raises(ValueError):
            cls().prepare(part, linked)
    for name, _, _, _ in cls.shapes:
        for schedule in ("split", "linked"):
            for prefix in ("benchmark", "setup", "verify"):
                assert callable(getattr(cls, prefix + "_" + name + "_" + schedule))


@pytest.mark.parametrize("name", ["joint", "query", "out", "vocab"])
@torch.inference_mode()
def test_both(gb10, name):
    cls = benchmark()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        a, b = cls(), cls()
        rng = torch.cuda.get_rng_state()
        _, k, n, prev = next(s for s in cls.shapes if s[0] == name)
        for task, tag, device in [
            (a, "split", torch.device("cuda")),
            (b, "linked", torch.device("cuda", torch.cuda.current_device())),
        ]:
            task.kernel = gb10
            task.device = device
            getattr(task, "setup_" + name + "_" + tag)()
            assert task.params["input_width"] == k and task.params["output_width"] == n
            assert task.params["panels"] == (1 if task is b else 128 // prev)
            assert task.params["positions"] == 128
            assert task.params["output_elements"] == task.out.numel() == 128 * n
        assert len(a.params["input_sha256"]) == 64
        assert a.params["input_sha256"] == b.params["input_sha256"]
        assert torch.equal(rng, torch.cuda.get_rng_state())
        cls.compare(a.out, b.out)
        g, h = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with (
            gb10.front.observe(graph_only=True) as hits,
            torch.cuda.graph(g, stream=stream),
        ):
            getattr(b, "benchmark_" + name + "_linked")()
        assert hits == ["vocab12_d128" if name == "vocab" else "bf16_" + name + "128"]
        with torch.cuda.graph(h, stream=stream):
            ref = getattr(b, "verify_" + name + "_linked")()
        for i in range(3):
            if i == 1:
                b.x[::3].neg_()
            if i == 2:
                b.x[128 - 32 :, :].zero_()
            ref.fill_(torch.nan)
            b.out.fill_(torch.nan)
            g.replay()
            h.replay()
            cls.compare(b.out, ref)
            assert torch.isfinite(b.out).all()
            if i == 0:
                cls.compare(b.out, a.out)
    torch.cuda.current_stream().wait_stream(stream)
