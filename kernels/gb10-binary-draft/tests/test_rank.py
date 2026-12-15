from pathlib import Path

import pytest
import torch
from kernels import get_local_kernel
from oracle import expected


@pytest.fixture(scope="session")
def kernel():
    return get_local_kernel(Path(__file__).resolve().parents[1] / "build")


@pytest.fixture
def gpu(kernel):
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA GB10":
        pytest.skip("A GB10 host is required")
    torch.manual_seed(741)
    with torch.no_grad():
        yield kernel


def _same(a, b):
    assert a.dtype == b.dtype == torch.bfloat16
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("g", [128, 256])
@pytest.mark.parametrize("d", range(1, 9))
@pytest.mark.kernels_ci
def test_integers(gpu, g, d):
    x = torch.randn(d, 1, 2048, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(96, 2048, device="cuda", dtype=torch.bfloat16)
    w[1] = 0
    w[2, ::3] = -0.0
    op = gpu.prepare_binary_draft(w, group=g)
    assert isinstance(op, gpu.BinaryDraft)
    assert op.nbytes == w.numel() // 8 + w.numel() // g * 4
    _same(op(x), expected(x, w, g))


@pytest.mark.parametrize("g", [128, 256])
def test_graph(gpu, g):
    # Exercise an odd BF16 storage offset and a row block beyond the first 4096.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        w = torch.randn(4128, 2048, dtype=torch.bfloat16, device="cuda")
        src = w.flatten()[1:2049].clone()
        sample = torch.empty(2049, device="cuda", dtype=torch.bfloat16)[1:]
        sample.copy_(src)
        op = gpu.BinaryDraft(w, group=g)
        op.project(sample)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = op.project(sample)
        for x in (src, src.flip(0), torch.zeros_like(src), src * 2**-60, src * 65536):
            sample.copy_(x)
            graph.replay()
            _same(y, expected(x, w, g))
    torch.cuda.current_stream().wait_stream(stream)


def test_api(gpu):
    w = torch.randn(64, 2048, dtype=torch.bfloat16, device="cuda")
    x = w[:1]
    op = gpu.BinaryDraft(w)
    for bad in (w[:33], w.t(), w.float(), w[:, ::2], w.cpu(), w * torch.inf):
        with pytest.raises(ValueError):
            gpu.BinaryDraft(bad)
    for g in [64, 128.0, True]:
        with pytest.raises(ValueError):
            gpu.BinaryDraft(w, group=g)
    for bad in (x.cpu(), w[:0], w[:9], x.float(), x[:, ::2], w[:6:2]):
        with pytest.raises(ValueError):
            op.project(bad)
    with torch.enable_grad(), pytest.raises(ValueError):
        op.project(x)
    op.words.zero_()
    with pytest.raises(ValueError):
        op.project(x)
    op = gpu.BinaryDraft(w)
    op.group = 256.0
    with pytest.raises(ValueError):
        op.project(x)
    op = gpu.BinaryDraft(w)
    op.rows = 2**20
    with pytest.raises(ValueError):
        op.project(x)


def test_boundaries(gpu):
    vals = torch.tensor(
        [0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 126.5, -127.0],
        device="cuda",
        dtype=torch.bfloat16,
    )
    x = vals.repeat(8, 256)
    w = torch.randn(64, 2048, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        op = gpu.BinaryDraft(w)
        _same(op(x), expected(x, w, 256))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("g", [128, 256])
def test_halfway_scales(gpu, g):
    # PyTorch CUDA scales by a rounded reciprocal for a Python scalar divisor.
    # These inputs distinguish 63 from 64 before the first integer dot product.
    peaks = torch.tensor(
        [8.9375, 9.0, 10.9375, 12.9375], device="cuda", dtype=torch.bfloat16
    )
    x = peaks.new_zeros((8, 2048))
    x[:, ::g] = peaks.repeat(2)[:, None]
    x[:, 1::g] = x[:, ::g] * 0.5
    x[4:, 1::g].neg_()
    w = x.new_ones((64, 2048))
    w[::2, 1::g] = -1.0
    op = gpu.prepare_binary_draft(w, group=g)
    for d in (1, 3, 8):
        _same(op(x[:d]), expected(x[:d], w, g))
