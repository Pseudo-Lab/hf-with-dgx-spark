"""Independent-state, FP32 reduction and scope checks for the Rust prompt scan."""

from contextvars import Context

import pytest
import torch


def test_nested_scan(kernel):
    scan = kernel.chunk_scan
    assert scan._active.get() is None
    with kernel.rust_scan() as outer:
        assert not outer and scan._active.get() is outer
        assert Context().run(scan._active.get) is None
        with kernel.rust_scan(False):
            assert scan._active.get() is None
        with pytest.raises(RuntimeError), kernel.rust_scan() as inner:
            assert scan._active.get() is inner and inner is not outer
            raise RuntimeError()
        assert scan._active.get() is outer
    assert scan._active.get() is None
    for wrong in ("yes", 1, None):
        with pytest.raises(TypeError), kernel.rust_scan(wrong):
            pass


def test_vector_alignment(kernel):
    aligned = torch.empty(64)
    shifted = aligned[1:]
    assert kernel.chunk_scan._aligned(*([aligned] * 6))
    for i in range(6):
        args = [aligned] * 6
        args[i] = shifted
        assert not kernel.chunk_scan._aligned(*args)


def _inputs(n, adverse=True):
    c = (n + 63) // 64

    def normal(*shape):
        return torch.randn(1, 32, *shape, device="cuda", dtype=torch.float32)

    q, k = (normal(c, 64, 128) * 0.016 for _ in range(2))
    a = normal(c, 128, 64).transpose(-1, -2) * 0.016
    v = normal(c, 128, 64).transpose(-1, -2) * 0.25
    g = normal(c, 64, 64) * 0.016
    decay = normal(c).sigmoid()
    state = normal(128, 128)
    if adverse:
        state[:, 0].fill_(-0.0)
        v[:, 0].zero_()
        a[:, 0].zero_()
        k[:, 0].fill_(-0.0)
        q[:, 1] *= 2**-118
        v[:, 1] *= 2**-113
        k[:, 1] *= 2**-93
        state[:, 1] *= 2**-110
        state[:, 2].fill_(2**-126)
        decay[:, 3].zero_()
        v[:, 4] *= 2**39
    return q, k, a, v, g, decay, state, n


@pytest.mark.parametrize("n", [256, 257, 319, 320, 321, 847, 2049, 4097, 8193, 32768])
@torch.inference_mode()
def test_exact_scan(n, kernel, gb10, same):
    scan = kernel.chunk_scan
    args = _inputs(n)
    assert scan.eligible(*args)
    start = args[-2].clone()
    with kernel.rust_scan() as seen:
        y, last = scan.dispatch(*args)
    assert seen == {"delta_scan": 1}
    assert last.data_ptr() != args[-2].data_ptr()
    same(start, args[-2])
    for fn in (scan.scan, gb10.prefill._loop):
        expected, state = fn(*args)
        same(y, expected)
        same(last, state)


@torch.inference_mode()
def test_graph_replay(kernel, gb10, same):
    scan = kernel.chunk_scan
    args = _inputs(339, False)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), kernel.rust_scan() as seen:
        assert scan.eligible(*args)
        scan.dispatch(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = scan.dispatch(*args)
        for adverse in (True, False):
            for dst, src in zip(args[:-1], _inputs(339, adverse)[:-1], strict=True):
                dst.copy_(src)
            graph.replay()
            for got, wanted in zip(actual, gb10.prefill._loop(*args), strict=True):
                same(got, wanted)
        assert seen == {"delta_scan": 2}
    torch.cuda.current_stream().wait_stream(stream)


@torch.inference_mode()
def test_fallback(kernel, gb10, same, monkeypatch):
    scan = kernel.chunk_scan
    args = list(_inputs(257))
    expected = scan.scan(*args)

    def unchanged():
        assert scan.eligible(*args)
        with kernel.rust_scan() as seen:
            for got, ref in zip(scan.dispatch(*args), expected, strict=True):
                same(got, ref)
        assert not seen

    with monkeypatch.context() as mp:
        mp.setattr(scan, "qualified", lambda name, device: name != "rust_scan")
        unchanged()
    with monkeypatch.context() as mp:
        mp.setattr(scan.membership, "_loaded", lambda device: None)
        unchanged()
    orig = args[-2]
    args[-2] = torch.empty(orig.numel() + 1, device=orig.device)[1:].view_as(orig)
    args[-2].copy_(orig)
    unchanged()
