"""Run the narrow INT8 schedules under the Hugging Face benchmark contract."""

import importlib.util
from pathlib import Path

import pytest
import torch


def benchmark():
    p = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_narrow_int8", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen4NarrowINT8, module.Qwen4LinkedBF16.compare


def test_fields():
    cls, compare = benchmark()
    assert cls.bitwise_verification and cls.cuda_graph
    assert cls.shapes == tuple(
        (op + str(t), k, n, t)
        for op, k, n in (
            ("joint", 2048, 12288),
            ("query", 2048, 8192),
            ("output", 4096, 2048),
        )
        for t in range(1, 9)
    )
    z = torch.zeros(3, 2, dtype=torch.bfloat16)
    compare(z, z.clone())
    b = z.clone()
    b[0, 0] = -0.0
    for x in (z, z.flatten(), z.float(), z[1:], b):
        with pytest.raises(RuntimeError, match="bit mismatch"):
            compare(x, z)
    for part, narrow in (
        ("joint1", 1),
        ("output9", False),
        ("query0", True),
        (8.0, False),
    ):
        with pytest.raises(ValueError):
            cls().prepare(part, narrow)
    for name, _, _, _ in cls.shapes:
        for schedule in ("original", "narrow"):
            for prefix in ("benchmark", "setup", "verify"):
                assert callable(getattr(cls, prefix + "_" + name + "_" + schedule))


@pytest.mark.parametrize(
    "name", [p + str(i) for p in ("joint", "query", "output") for i in range(1, 9)]
)
@torch.inference_mode()
def test_both(gb10, name):
    cls, compare = benchmark()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        a, b = cls(), cls()
        rng = torch.cuda.get_rng_state()
        _, k, n, t = next(s for s in cls.shapes if s[0] == name)
        for task, tag, device in [
            (a, "original", torch.device("cuda")),
            (b, "narrow", torch.device("cuda", torch.cuda.current_device())),
        ]:
            task.kernel = gb10
            task.device = device
            getattr(task, "setup_" + name + "_" + tag)()
            assert task.params["input_width"] == k and task.params["output_width"] == n
            assert task.params["narrow"] is (task is b)
            assert task.params["positions"] == t
            assert task.pair_baseline == (n == 8192 or (k == 4096 and t <= 2))
            assert task.params["output_elements"] == task.out.numel() == t * n
        assert len(a.params["input_sha256"]) == 64
        assert a.params["input_sha256"] == b.params["input_sha256"]
        assert torch.equal(rng, torch.cuda.get_rng_state())
        compare(a.out, b.out)
        g, h = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with (
            gb10.front.observe(graph_only=True) as hits,
            torch.cuda.graph(g, stream=stream),
        ):
            getattr(b, "benchmark_" + name + "_narrow")()
        assert hits == [("z_" if n == 12288 else "") + f"nq_{k}_{t}"]
        with torch.cuda.graph(h, stream=stream):
            ref = getattr(b, "verify_" + name + "_narrow")()
        for i in range(3):
            if i == 1:
                b.x[::3].neg_()
            if i == 2:
                b.x[-1].zero_()
            ref.fill_(torch.nan)
            b.out.fill_(torch.nan)
            g.replay()
            h.replay()
            compare(b.out, ref)
            assert torch.isfinite(b.out).all()
            if i == 0:
                compare(b.out, a.out)
    torch.cuda.current_stream().wait_stream(stream)
