"""Run the stable wide job schedulers under the Hugging Face benchmark contract."""

import importlib.util
from pathlib import Path

import pytest
import torch


def benchmark():
    p = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_expert_jobs", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen4ExpertJobs


def test_fields():
    cls = benchmark()
    assert cls.bitwise_verification and cls.cuda_graph
    for bad in (256.0, 1, 128, "256", None):
        with pytest.raises(ValueError):
            cls.labels(bad, "spread")
    with pytest.raises(ValueError):
        cls.labels(256, "hot")
    with pytest.raises(ValueError):
        cls().prepare(256, "common", 1)
    for n in (256, 512, 1024):
        for pattern in ("common", "spread"):
            ids = cls.labels(n, pattern)
            assert all(
                len(set(v)) == len(v) == 8 and min(v) >= 0 and max(v) < 256 for v in ids
            )
            table = cls.table(ids)
            assert len(table) == 248 + n // 4
            assert all(len(r) == 33 for r in table)
            limit = -1
            for e, *slots in table:
                active = [t for t in slots if t >= 0]
                if not active:
                    assert e == -1
                    continue
                assert slots == sorted(active) + [-1] * (32 - len(active))
                assert active[0] > limit
                limit = active[0]
                assert all(ids[t // 8][t % 8] == e for t in active)
            assert sorted(t for _, *js in table for t in js if t >= 0) == list(
                range(n * 8)
            )
            for k in ("original", "ranked"):
                for key in ("setup", "benchmark", "verify"):
                    assert callable(getattr(cls, f"{key}_g{n}_{pattern}_{k}"))


@pytest.mark.parametrize("n", [256, 512, 1024])
@pytest.mark.parametrize("pattern", ["common", "spread"])
@torch.inference_mode()
def test_changed_ids(gb10, n, pattern):
    cls = benchmark()
    a, b = cls(), cls()
    for obj, ranked in ((a, False), (b, True)):
        obj.device = torch.device("cuda")
        obj.kernel = gb10
        obj.prepare(n, pattern, ranked)
    assert a.params == b.params | {"ranked": False}
    g = torch.cuda.CUDAGraph()
    with gb10.front.observe(graph_only=True) as calls, torch.cuda.graph(g):
        a.invoke()
        b.invoke()
    assert calls == ["compact_wide", f"rank_jobs_{n}"]
    for shift in (0, 3, 31):
        b.x.copy_(a.x.roll(shift, 0))
        a.x.copy_(b.x)
        g.replay()
        assert torch.equal(a.out, b.out)
        assert b.out.tolist() == cls.table(b.x.tolist())
