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
    "case,n,period,steps,vector",
    [
        ("pair_full", 2, 1, 4, False),
        ("pair_four", 2, 4, 4, False),
        ("eight_full", 8, 1, 4, False),
        ("eight_two", 8, 2, 4, False),
        ("eight_four", 8, 4, 4, False),
        ("pair_tail", 2, 8, 19, False),
        ("pair_tail_vec", 2, 8, 19, True),
        ("eight_tail", 8, 8, 19, False),
        ("eight_tail_vec", 8, 8, 19, True),
        ("eight_long", 8, 8, 48, False),
        ("eight_long_vec", 8, 8, 48, True),
        ("pair_tail_bits", 2, 8, 19, True),
        ("eight_tail_bits", 8, 8, 19, True),
        ("eight_long_bits", 8, 8, 48, True),
        ("five_final_vec", 5, 8, 15, True),
        ("five_final_bits", 5, 8, 15, True),
        ("eight_final_vec", 8, 8, 63, True),
        ("eight_final_bits", 8, 8, 63, True),
        ("pair_tail_striped", 2, 8, 19, True),
        ("eight_tail_striped", 8, 8, 19, True),
        ("eight_long_striped", 8, 8, 48, True),
        ("five_final_striped", 5, 8, 15, True),
        ("eight_final_striped", 8, 8, 63, True),
    ],
)
@torch.inference_mode()
def test_replay_new_inputs(gb10, kernel, case, n, period, steps, vector):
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
        expected = (
            "batch_delta8"
            if period != 8
            else ("batch_delta16_v8" if vector else "batch_delta16_l8")
        )
        packed = case.endswith(("_bits", "_striped"))
        striped = case.endswith("_striped")
        if packed:
            expected = "batch_delta4_e8" if striped else "batch_delta16_e8"
            assert job.params["warps"] == (4 if striped else 16)
        assert job.params.get("pack_exponents", False) is packed
        assert job.plan.pack_exponents is packed
        assert job.plan.calls == {expected: steps}
        assert job.steps == steps and job.plan.vector is vector
        assert not job.plan.packed and not job.plan.depth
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
            if period == 8:
                assert job.plan.command.item() == 8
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


@pytest.mark.parametrize("count", [4, 15, 19, 48, 63])
def test_result_allocation(count):
    cls = workload()
    buf, s, y = cls.storage(2, "cpu", count=count)
    assert y.shape == (count, 2, 32, 128)
    assert buf.nbytes == s.nbytes + y.nbytes
    assert y.data_ptr() == buf.data_ptr() + s.nbytes


def test_replay_step():
    cls = workload()
    assert cls.steps == 4
    names = sorted(x[10:] for x in vars(cls) if x.startswith("benchmark_"))
    assert len(names) == 23
    striped = {
        name.removesuffix("_striped") for name in names if name.endswith("_striped")
    }
    assert striped == {
        "pair_tail",
        "eight_tail",
        "eight_long",
        "five_final",
        "eight_final",
    }
    assert all(name + "_bits" in names for name in striped)
    assert all(
        hasattr(cls, "setup_" + x) and hasattr(cls, "verify_" + x) for x in names
    )
