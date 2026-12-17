"""Independent raw and compressed graphs for every BF16 bit pattern."""

import importlib
import importlib.util
from pathlib import Path

import pytest
import torch


def workload():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("gb10_hf_restore", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Qwen4DeltaRestore


def test_all_binary_words():
    cls = workload()
    data = cls.inputs("cpu", 512, None)
    words = torch.arange(65536, dtype=torch.int64).short()
    cls.compare(data.view(-1)[:65536], words)
    changed = data.clone()
    changed.view(-1)[32768] = 0
    with pytest.raises(RuntimeError, match="bit mismatch"):
        cls.compare(data, changed)
    changed.copy_(data)
    changed.view(-1)[0x7FC1] = 0x7FC0
    with pytest.raises(RuntimeError, match="bit mismatch"):
        cls.compare(data, changed)
    for bad in (data.view(torch.bfloat16), data[:511], data.int()):
        with pytest.raises(RuntimeError, match="bit mismatch"):
            cls.compare(data, bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
@pytest.mark.parametrize(
    "case,rows,step",
    [
        ("all_bits", 512, -1),
        ("limit", 512, 32),
        ("medium", 7872, 256),
        ("dense", 30400, 0),
        ("exceptions", 30400, 256),
    ],
)
@torch.inference_mode()
def test_both_graphs(kernel, gb10, case, rows, step):
    cls = workload()
    job = cls()
    job.kernel = kernel
    job.device = torch.device("cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        getattr(job, "setup_" + case)()
        info = job.params
        n = rows * 4096
        count = 61440 if step == -1 else n // step if step else 0
        assert info["exception_stride"] == step
        assert info["exception_count"] == count
        assert info["packed_bytes"] == n * 3 // 2 + count * 4
        assert info["raw_bytes"] == n * 2
        assert job.out.data_ptr() != job.ref.data_ptr() != job.raw.data_ptr()
        restore = getattr(job, "benchmark_" + case)
        oracle = getattr(job, "verify_" + case)
        graph, ref = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            restore()
        with torch.cuda.graph(ref, stream=stream):
            expected = oracle()
        job.out.fill_(1234)
        expected.fill_(-1)
        graph.replay()
        ref.replay()
        cls.compare(job.out, expected)
        cls.compare(job.out, job.raw)
        # Mutating the original must not edit the compressed side.
        job.raw.view(-1)[-1].bitwise_xor_(1)
        ref.replay()
        graph.replay()
        with pytest.raises(RuntimeError, match="bit mismatch"):
            cls.compare(job.out, expected)
        # Refresh the same captured buffers without retracing either graph.
        mod = importlib.import_module(kernel.__name__ + ".checkpoint")
        replacement = mod.encode(job.fns, job.raw.view(torch.bfloat16), 53)
        assert replacement is not None
        job.packed.words.copy_(replacement.words)
        job.packed.side.copy_(replacement.side)
        graph.replay()
        cls.compare(job.out, expected)
        if case == "limit":
            job.raw.view(-1)[-1] = 0
            assert mod.encode(job.fns, job.raw.view(torch.bfloat16), 53) is None
    torch.cuda.current_stream().wait_stream(stream)
