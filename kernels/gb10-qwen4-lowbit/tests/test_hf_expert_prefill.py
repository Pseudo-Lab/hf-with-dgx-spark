"""Run the BF16 prefill projections under the Hugging Face benchmark contract."""

import importlib.util
from pathlib import Path

import pytest
import torch


def benchmark(n=38):
    p = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_expert_prefill", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return (
        module.Qwen4ExtendedExperts if n > 8192 else module.Qwen4PrefillExperts
    ), module.Qwen4LinkedBF16.compare


def test_fields():
    cls, _ = benchmark()
    assert cls.bitwise_verification and cls.cuda_graph
    assert set(cls.counts) == {38, 2045, 8154, 8195, 16676}
    for bad in (True, 38.0, 1, "38", None):
        with pytest.raises(ValueError):
            cls.histogram(bad)
    for bad in (0, 1, "old", None):
        with pytest.raises(ValueError):
            cls().prepare(38, bad)
    for n in cls.counts:
        counts = cls.histogram(n)
        assert len(counts) == 256 and max(counts) <= n and sum(counts) == 8 * n
        for kind in ("original", "staged"):
            for prefix in ("benchmark", "setup", "verify"):
                owner, _ = benchmark(n)
                assert owner.cuda_graph is (n <= 8192) and owner.bitwise_verification
                assert callable(getattr(owner, prefix + f"_p{n}_" + kind))


@pytest.mark.parametrize("n", [38, 2045, 8154, 8195, 16676])
@torch.inference_mode()
def test_both(gb10, n):
    cls, compare = benchmark(n)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        a, b = cls(), cls()
        rng = torch.cuda.get_rng_state()
        name = f"p{n}"
        for task, tag, device in [
            (a, "original", torch.device("cuda")),
            (b, "staged", torch.device("cuda", torch.cuda.current_device())),
        ]:
            task.kernel = gb10
            task.device = device
            getattr(task, "setup_" + name + "_" + tag)()
            assert (
                task.params["tokens"] == n
                and task.params["rows"] == 8 * n
                and task.params["staged"] == (task is b)
            )
            assert task.params["output_elements"] == task.out.numel() == n * 2048
            assert task.ids.flatten().cpu().bincount(
                minlength=256
            ).tolist() == cls.histogram(n)
            assert task.ids.sort(-1).values.diff(dim=-1).gt(0).all()
            assert task.up.literals.numel() > 0 and task.down.literals.numel() > 0
        assert len(a.params["input_sha256"]) == 64
        assert a.params["input_sha256"] == b.params["input_sha256"]
        assert torch.equal(rng, torch.cuda.get_rng_state())
        compare(a.out, b.out)
        g, h = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with (
            gb10.front.observe(graph_only=True) as hits,
            torch.cuda.graph(g, stream=stream),
        ):
            getattr(b, "benchmark_" + name + "_staged")()
        assert hits[0] == "w3_inverse" and any(v.startswith("exp_fused_") for v in hits)
        if n >= 2045:
            assert {"exp_fused_long_up", "exp_fused_long_down"}.issubset(hits)
        verify = getattr(b, "verify_" + name + "_staged")
        if cls.cuda_graph:
            with torch.cuda.graph(h, stream=stream):
                ref = verify()
        prev = None
        for i in range(3):
            if i == 1:
                b.x[::3].neg_()
            if i == 2:
                b.gates[::5].zero_()
            b.out.fill_(torch.nan)
            g.replay()
            if cls.cuda_graph:
                ref.fill_(torch.nan)
                h.replay()
            else:
                ref = verify()
            compare(b.out, ref)
            assert torch.isfinite(b.out).all()
            if i == 0:
                compare(b.out, a.out)
            if prev is not None:
                assert not torch.equal(b.out, prev)
            prev = b.out.clone()
    torch.cuda.current_stream().wait_stream(stream)
