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
@pytest.mark.parametrize("heads", [False, True])
def test_exact_scan(n, kernel, gb10, same, heads):
    scan = kernel.chunk_scan
    args = _inputs(n)
    assert scan.eligible(*args)
    start = args[-2].clone()
    with kernel.rust_scan(head_first=heads) as seen:
        y, last = scan.dispatch(*args)
    assert seen == {("delta_scan_heads" if heads else "delta_scan"): 1}
    assert last.data_ptr() != args[-2].data_ptr()
    same(start, args[-2])
    for fn in (scan.scan, gb10.prefill._loop):
        expected, state = fn(*args)
        same(y, expected)
        same(last, state)


@pytest.mark.parametrize("power", [-82, -79])
@torch.inference_mode()
def test_scan_sgemm_zero_signs(power, kernel, gb10, same):
    # Single last product. -2^-152 rounds to negative zero, -2^-149
    # is exactly representable. The two K=64 and K=128 epilogues differ.
    args = _inputs(256, False)
    q, k, a, v, g, d, state, _n = args
    for plane in args[:-1]:
        plane.zero_()
    q[..., -1] = a[..., -1] = g[..., -1] = 2.0**-70
    k[..., -1, :] = 2.0**-70
    v[..., -1, :] = -(2.0**power)
    state[..., -1, :] = -(2.0**power)
    d.zero_()
    v0 = v[:, :, 0]
    for left, right, neg in (
        (a[:, :, 0], state, True),
        (q[:, :, 0], state, True),
        (g[:, :, 0], v0, False),
        (k[:, :, 0].transpose(-1, -2), v0, False),
    ):
        y = left @ right
        ref = -(2.0**-149) if power == -79 else (-0.0 if neg else 0.0)
        same(y, torch.full_like(y, ref))
    # The value residual is a strided subtraction. Preserve its layout.
    want = gb10.prefill._loop(*args)
    for enabled, heads in ((True, False), (False, False), (True, True)):
        with kernel.rust_scan(enabled, head_first=heads) as calls:
            got = kernel.chunk_scan.dispatch(*args)
        assert calls == (
            {("delta_scan_heads" if heads else "delta_scan"): 1} if enabled else {}
        )
        for x, y in zip(got, want, strict=True):
            same(x, y)


@torch.inference_mode()
@pytest.mark.parametrize("heads", [False, True])
def test_graph_replay(kernel, gb10, same, heads):
    scan = kernel.chunk_scan
    args = _inputs(339, False)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), kernel.rust_scan(head_first=heads) as seen:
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
        assert seen == {("delta_scan_heads" if heads else "delta_scan"): 2}
    torch.cuda.current_stream().wait_stream(stream)


@torch.inference_mode()
@pytest.mark.parametrize("heads", [False, True])
def test_fallback(kernel, gb10, same, monkeypatch, heads):
    scan = kernel.chunk_scan
    args = list(_inputs(257))
    expected = scan.scan(*args)

    def unchanged():
        assert scan.eligible(*args)
        with kernel.rust_scan(head_first=heads) as seen:
            for got, ref in zip(scan.dispatch(*args), expected, strict=True):
                same(got, ref)
        assert not seen

    with monkeypatch.context() as mp:
        mp.setattr(
            scan,
            "qualified",
            lambda name, device: name != ("rust_scan_heads" if heads else "rust_scan"),
        )
        unchanged()
    with monkeypatch.context() as mp:
        mp.setattr(scan.membership, "_loaded", lambda device: None)
        unchanged()
    orig = args[-2]
    args[-2] = torch.empty(orig.numel() + 1, device=orig.device)[1:].view_as(orig)
    args[-2].copy_(orig)
    unchanged()


def test_order_guards(kernel):
    order = kernel.chunk_scan._head_first
    with pytest.raises(TypeError), kernel.rust_scan(head_first=1):
        pass
    with pytest.raises(ValueError), kernel.rust_scan(False, head_first=True):
        pass
    assert not order.get()
    with kernel.rust_scan(head_first=True):
        assert order.get() and not Context().run(order.get)
        with pytest.raises(RuntimeError), kernel.rust_scan():
            assert not order.get()
            raise RuntimeError
        assert order.get()
    assert not order.get()


@torch.inference_mode()
def test_head_order_raw(kernel, gb10, same):
    scan = kernel.chunk_scan
    # Two partial tiles, including signed zeros and subnormals. Keep
    # sanitizer jobs small but cover all 128 independent blocks.
    for n in (257, 339):
        args = _inputs(n)
        assert scan.eligible(*args)
        with kernel.rust_scan(head_first=True) as calls:
            actual = scan.dispatch(*args)
        assert calls == {"delta_scan_heads": 1}
        for got, ref in zip(actual, gb10.prefill._loop(*args), strict=True):
            same(got, ref)
