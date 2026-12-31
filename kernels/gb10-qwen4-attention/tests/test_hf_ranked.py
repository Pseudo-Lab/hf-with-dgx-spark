"""Check actual HF workload replays against 16 independent PyTorch operations."""

import importlib.util
from pathlib import Path

import pytest
import torch


def workload():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_qsa_hf_ranked", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Qwen4RankedAttention


@pytest.mark.parametrize("suffix", ["4", "8", "16", "32"])
@pytest.mark.parametrize("layout", ["joint", "split", "rust", "striped"])
@torch.inference_mode()
def test_ranked_replay(kernel, gb10, same, suffix, layout):
    cls = workload()
    name = layout + suffix
    assert cls.bitwise_verification and cls.cuda_graph
    instance = cls()
    instance.kernel = kernel
    instance.device = torch.device("cuda")
    launch = getattr(instance, "benchmark_" + name)
    reference = getattr(instance, "verify_" + name)
    torch.manual_seed(cls.seed)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        getattr(instance, "setup_" + name)()
        reference()
        launch()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        for change in range(3):
            if change == 1:
                instance.q.neg_()
                instance.iq.zero_()
                instance.v.mul_(-0.5)
                instance.k.mul_(-0.75)
            elif change == 2:
                # All columns but #511 and #512 agree. The next dot
                # must be formed as (1 - 1) + 2^-25 on every row.
                instance.iq[:, :, 0, [0, 1, 16]] = 1
                g = instance.groups.zero_()
                g[:, :511, 0] = 1
                g[:, 511, 0] = 2.0**-26
                g[:, 512, [0, 1, 16]] = g.new_tensor([1.0, 2.0**-25, -1.0])
                instance.q.zero_()
                instance.k.zero_()
                instance.v.zero_()[:, :, 2048:2052] = 1.0
            instance.out.view(torch.uint8).fill_(255)
            kernel.watch.mark(
                instance.k, instance.v, instance.unsafe, None, len(instance.unsafe)
            )
            if instance.striped:
                assert instance.physical.data_ptr() != instance.k.data_ptr()
                kernel.watch._write(instance.physical, instance.k)
            graph.replay()
            same(instance.out, reference())
            with kernel.ranking.observe(prior=not instance.rust) as trace:
                actual = kernel.causal.selection(
                    instance.iq, instance.groups, instance.positions
                )
            assert trace == ([(len(instance.unsafe) // 4, 16)] if instance.rust else [])
            same(actual, instance.reference_mask())
    torch.cuda.current_stream().wait_stream(stream)
