"""Two independent captures and every live byte of a four-step DeltaNet run."""

import importlib.util
from pathlib import Path

import pytest
import torch


def workload():
    script = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_batch", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen4BatchDelta


def test_exact_storage():
    cls = workload()
    raw, s, y = cls.storage(2, "cpu")
    raw.zero_()
    assert raw.nbytes == s.nbytes + y.nbytes
    saved = raw.clone()
    cls.compare(raw, saved)
    # Pure sign-bit changes at both ends of both typed regions.
    for data in (s, y):
        for index in (0, -1):
            data.flatten()[index] = -0.0
            with pytest.raises(RuntimeError, match="bit mismatch"):
                cls.compare(raw, saved)
            assert (raw != saved).sum().item() == 1
            raw.zero_()
    for bad in (raw, saved.view(torch.int16), saved[:-1]):
        with pytest.raises(RuntimeError, match="bit mismatch"):
            cls.compare(raw, bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
@pytest.mark.parametrize(
    "case,n,period",
    [
        ("pair_full", 2, 1),
        ("pair_four", 2, 4),
        ("eight_full", 8, 1),
        ("eight_two", 8, 2),
        ("eight_four", 8, 4),
    ],
)
@torch.inference_mode()
def test_replay_new_inputs(gb10, kernel, case, n, period):
    job = workload()()
    job.kernel = kernel
    job.device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        getattr(job, "setup_" + case)()
        assert job.params["slots"] == n and job.params["period"] == period
        graph, ref = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            getattr(job, "benchmark_" + case)()
        with torch.cuda.graph(ref, stream=stream):
            wanted = getattr(job, "verify_" + case)()
        assert job.plan.calls == {"batch_delta8": 4}
        previous = None
        for i in range(3):
            if i:
                job.start.normal_()
                job.x.normal_()
                job.ab.normal_()
            job.out.fill_(113)
            job.ref.fill_(211)
            job.stripe.records.fill_(float("nan"))
            graph.replay()
            snapshot = job.out.clone()
            ref.replay()
            assert torch.equal(snapshot, job.out)
            job.compare(job.out, wanted)
            assert torch.isfinite(job.outputs).all() and torch.isfinite(job.state).all()
            if previous is not None:
                assert not torch.equal(previous, job.out)
            previous = snapshot
            # Signed zero or a one-bit error must be visible before a replay.
            job.out[-1].bitwise_xor_(1)
            with pytest.raises(RuntimeError, match="bit mismatch"):
                job.compare(job.out, wanted)
            graph.replay()
            job.compare(job.out, wanted)
    torch.cuda.current_stream().wait_stream(stream)
