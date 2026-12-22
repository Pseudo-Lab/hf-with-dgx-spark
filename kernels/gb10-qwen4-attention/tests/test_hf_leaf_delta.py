"""Compare all Gated DeltaNet leaf outputs and transition records under the Hugging Face benchmark contract."""

import importlib.util
from pathlib import Path

import pytest
import torch


def benchmark():
    p = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_leaf_delta", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen4LeafDelta


def test_fields():
    cls = benchmark()
    assert (
        cls.bitwise_verification
        and cls.cuda_graph
        and cls.shapes == (12, 22, 32, 42, 52, 62, 17, 44)
    )
    z = torch.zeros(2, 3, dtype=torch.float32).view(torch.uint8)
    cls.compare(z, z.clone())
    b = z.clone()
    b.view(torch.float32)[0, 0] = -0.0
    for x in (z, z.flatten(), z.float(), z[1:], b):
        with pytest.raises(RuntimeError, match="bit mismatch"):
            cls.compare(x, z)
    for shape, fork in ((12, 1), (0, False), (3, True), (12.0, True)):
        with pytest.raises(ValueError):
            cls().prepare(shape, fork)


@pytest.mark.parametrize("key", [12, 22, 32, 42, 52, 62, 17, 44])
@torch.inference_mode()
def test_graphs(kernel, gb10, monkeypatch, key):
    cls = benchmark()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    s, n = divmod(key, 10)
    with torch.cuda.stream(stream):
        a, b = cls(), cls()
        rng = torch.cuda.get_rng_state()
        for item, tag in ((a, "split"), (b, "fork")):
            item.device = torch.device("cuda")
            item.kernel = kernel
            getattr(item, "setup_" + tag + str(key))()
            assert item.params["stem"] == s and item.params["children"] == n
            assert item.out.numel() == (s + n) * (8192 + 32 * 260 * 4)
            assert item.params["launches"] == (1 if item is b else n)
        assert a.params["input_sha256"] == b.params["input_sha256"]
        assert torch.equal(rng, torch.cuda.get_rng_state())
        cls.compare(a.out, b.out)
        original = kernel.membership._launch
        seen = []

        def trace(fn, ctas, threads, *ptrs, **kw):
            seen.append((int(fn), ctas, threads, len(ptrs), kw))
            return original(fn, ctas, threads, *ptrs, **kw)

        monkeypatch.setattr(kernel.membership, "_launch", trace)
        g, h = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            getattr(b, "benchmark_fork" + str(key))()
        assert seen == [
            (int(b.funcs["verify_leaves"]), 64, 256, 8, {"control": s + n + (s << 32)})
        ]
        seen.clear()
        with torch.cuda.graph(h, stream=stream):
            ref = getattr(b, "verify_fork" + str(key))()
        assert seen == [(int(b.funcs["verify8"]), 64, 256, 8, {"control": s + 1})] * n
        for i in range(3):
            if i == 1:
                b.state.neg_()
            if i == 2:
                b.plans[1][0][0][0][-1].neg_()
                b.plans[0][0][-1][0][-1].neg_()
            ref.fill_(1)
            b.out.fill_(2)
            g.replay()
            h.replay()
            cls.compare(b.out, ref)
            if i == 0:
                cls.compare(a.out, b.out)
            else:
                assert not torch.equal(b.out, a.out)
    torch.cuda.current_stream().wait_stream(stream)
