"""Verify every word of the captured DeltaNet benchmark and its independent baseline."""

import importlib.util
from pathlib import Path

import pytest
import torch


def workload():
    script = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_delta_decay", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen4DeltaDecay


def test_fields():
    cls = workload()
    assert cls.lengths == (514, 2132, 8241, 17475, 32768)
    u = torch.zeros(104)
    cls.compare(u, u.clone())
    v = u.clone()
    v[-1] = -0.0
    for x in (u, u.view(-1), u.half(), u[1:], v):
        with pytest.raises(RuntimeError, match="bit mismatch"):
            cls.compare(x, u)
    with pytest.raises(ValueError):
        cls().prepare(513)


@pytest.mark.parametrize("n", [514, 2132, 8241, 17475, 32768])
@torch.inference_mode()
def test_replay(kernel, gb10, n, monkeypatch):
    task = workload()()
    task.kernel = kernel
    task.device = (
        torch.device("cuda")
        if n != 8241
        else torch.device("cuda", torch.cuda.current_device())
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        rng = torch.cuda.get_rng_state()
        getattr(task, "setup_p" + str(n))()
        assert torch.equal(rng, torch.cuda.get_rng_state())
        gold = task.reference()
        blocks = 32 * ((n + 63) // 64)
        assert task.params["ctas"] == blocks
        assert gold.shape == (blocks * 36864,) and task.params["output_words"] == len(
            gold
        )
        assert task.params["removed_bytes"] == blocks * 4224 * 4
        assert len(task.params["input_sha256"]) == 64
        module = kernel.fused.membership
        original = module._launch
        seen = []

        def record(fn, ctas, threads, *ptrs, **kwargs):
            seen.append((int(fn), ctas, threads, len(ptrs), kwargs["control"]))
            return original(fn, ctas, threads, *ptrs, **kwargs)

        monkeypatch.setattr(module, "_launch", record)
        a, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(a, stream=stream):
            getattr(task, "benchmark_p" + str(n))()
        with torch.cuda.graph(b, stream=stream):
            ref = getattr(task, "verify_p" + str(n))()
        assert seen == [
            (int(task.functions[name]), blocks, 256, ptrs, n)
            for name, ptrs in (("fused_delta_inline", 10), ("fused_delta_prepare", 12))
        ]
        for i in range(3):
            if i == 1:
                task.v[:, 0].neg_()
            if i == 2:
                task.cum[:, :, 0, 1].sub_(0.15)
            task.out.fill_(float("nan"))
            ref.fill_(float("nan"))
            a.replay()
            if i == 0:
                task.compare(task.out, gold)
            b.replay()
            task.compare(task.out, ref)
            if i:
                assert not torch.equal(gold.view(torch.int32), ref.view(torch.int32))
            if i == 0:
                # Every plane must participate, including its padded end.
                for plane in task.out.split(task.sizes):
                    plane.view(torch.int32)[-1].bitwise_xor_(1)
                    with pytest.raises(RuntimeError, match="bit mismatch"):
                        task.compare(task.out, ref)
                    a.replay()
                    task.compare(task.out, ref)
    torch.cuda.current_stream().wait_stream(stream)
