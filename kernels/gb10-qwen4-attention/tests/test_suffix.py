"""Bit checks for sparse decode, safety rows and reused captured graphs."""

import importlib
from unittest.mock import patch

import pytest
import torch


def _module(kernel):
    return importlib.import_module(f"{kernel.__name__}.suffix")


def _inputs(kernel, cap, d):
    buf = kernel.bounded.Prefix("cuda", cap)
    q = torch.randn(d, 1, 16, 256, device="cuda", dtype=torch.bfloat16)
    k, v = buf.keys.normal_(), buf.values.normal_()
    mask = torch.rand((d, cap), device=q.device) < 0.11
    mask[:, 0] = True
    pos = torch.arange(cap - d, cap, device=q.device)
    kernel.watch.mark(k, v, buf.unsafe, None, cap)
    return q, k, v, pos, mask, buf.unsafe


@pytest.mark.parametrize(
    "cap,d",
    [
        (4096, 1),
        (4096, 2),
        (8192, 3),
        (16384, 4),
        (32768, 1),
        (32768, 2),
        (32768, 3),
        (32768, 5),
        (32768, 6),
        (32768, 7),
        (32768, 8),
        (4096, 16),
        (8192, 16),
        (16384, 16),
        (32768, 16),
    ],
)
@torch.inference_mode()
def test_replay(kernel, gb10, same, cap, d):
    layer = _module(kernel)
    args = _inputs(kernel, cap, d)
    q, k, v, pos, mask, unsafe = args

    def current():
        return kernel.causal.attend(q, k, v, pos, mask, unsafe=unsafe)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with layer.observe() as calls:
            current()
        assert calls == [(cap, d)]
        graph = torch.cuda.CUDAGraph()
        with layer.observe() as calls, torch.cuda.graph(graph, stream=stream):
            y = current()
        assert calls == [(cap, d)]
        # Vary the live length in both directions. New candidates may not
        # expose an invalidated key or value in a later position.
        for end in (cap, 2051, 128 + d - 1, cap - 1, 64):
            pos.copy_(torch.arange(end - d, end, device=q.device))
            k[:, :, :end].normal_()
            v[:, :, :end].normal_()
            k[:, :, end:] = float("nan")
            v[:, :, end:] = float("nan")
            mask.random_(0, 2)
            mask[:, end:] = True
            mask[:, 0] = True
            if end == 2051:
                mask[:, 128:1024] = False
                q[0] *= 12
            kernel.watch.mark(k, v, unsafe, None, cap)
            graph.replay()
            with layer.observe(prior=True) as original:
                same(y, current())
            assert not original
            same(y, kernel.causal.attend(q, k, v, pos, mask))
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize(
    "case", ["nan-key", "inf-value", "nan-query", "overflow", "zero", "all-hidden"]
)
@torch.inference_mode()
@pytest.mark.parametrize("width", [5, 16])
def test_exceptions(kernel, gb10, same, case, width):
    layer = _module(kernel)
    args = _inputs(kernel, 8192, width)
    q, k, v, pos, mask, unsafe = args
    mask[:, 128:512] = False
    if case == "nan-key":
        k[:, :, 317] = torch.nan
    if case == "inf-value":
        v[:, :, 176] = torch.inf
    if case == "nan-query":
        q[-1, :, 1, :] = torch.nan
    if case == "overflow":
        q[0] = 2.0**105
        k[:, :, 129] = 2.0**45
    if case == "zero":
        k.mul_(0.0)
        v.mul_(0.0)
    if case == "all-hidden":
        mask.zero_()
    kernel.watch.mark(k, v, unsafe, None, 8192)
    actual = layer.attend(*args)
    assert actual is not None
    same(actual, kernel.causal.attend(q, k, v, pos, mask))
    striped = torch.empty_like(k)
    kernel.watch._write(striped, k)
    same(layer.attend(q, striped, v, pos, mask, unsafe, striped=True), actual)


@torch.inference_mode()
def test_guards(kernel, gb10):
    layer = _module(kernel)
    args = _inputs(kernel, 8192, 2)
    q, k, v, p, m, bad = args
    for j, value in enumerate(
        (q.float(), k[:, :, :32], v.transpose(1, 2), p.int(), m.byte(), bad[1:])
    ):
        assert layer.attend(*args[:j], value, *args[j + 1 :]) is None
    with patch.object(layer, "qualified", return_value=False):
        assert layer.attend(*args) is None
        with pytest.raises(RuntimeError, match="Striped K"):
            kernel.causal.attend(q, k, v, p, m, unsafe=bad, striped=True)
    misaligned = k.new_empty(k.numel() + 2)[2:].view_as(k)
    assert layer.attend(q, misaligned, v, p, m, bad, striped=True) is None
    with patch.object(layer.membership, "_loaded", return_value=None):
        assert layer.attend(*args) is None


@pytest.mark.parametrize("cap", [4096, 8192, 16384, 32768])
@torch.inference_mode()
def test_paired_suffix_graph(kernel, gb10, same, cap):
    layer = _module(kernel)
    args = _inputs(kernel, cap, 16)
    q, k, v, p, mask, bad = args
    f = layer.membership._loaded(q.device)
    assert f is not None
    assert layer.qualified("paired_suffix", q.device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ref = layer.attend(*args)
        launches = []
        launch = layer.membership._launch

        def record(fn, x, threads, *ptrs, **kw):
            launches.append((fn, x, threads, kw))
            return launch(fn, x, threads, *ptrs, **kw)

        graph = torch.cuda.CUDAGraph()
        with kernel.paired_suffix() as seen:
            with patch.object(layer.membership, "_launch", record):
                got = layer.attend(*args)
            same(got, ref)
            with torch.cuda.graph(graph, stream=stream):
                got = layer.attend(*args)
        assert seen == [cap, cap]
        assert launches == [
            (f[n], 8, 128, {"rows": 2, "planes": min(64, cap // 128), "control": cap})
            for n in ("query_pairs", "value_pairs")
        ]
        for end in [
            16,
            127,
            128,
            129,
            143,
            2048,
            2063,
            min(cap, 8207),
            cap - 1,
            cap,
            79,
        ]:
            p.copy_(torch.arange(end - 16, end, device=p.device))
            k[:, :, :end].normal_()
            v[:, :, :end].normal_()
            k[:, :, end:] = torch.nan
            v[:, :, end:] = torch.nan
            mask.random_(0, 2)
            mask[:, end:] = True
            mask[:, 0] = True
            if end >= 2048:
                mask[0::2, 128:512] = False
                mask[1::2, 512:1024] = False
            kernel.watch.mark(k, v, bad, None, cap)
            graph.replay()
            same(got, layer.attend(*args))
            assert torch.isfinite(got).all()
        assert seen == [cap, cap]
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize(
    "case",
    ["inf-value", "nan-key", "nan-query", "hidden", "zero", "overflow", "future"],
)
@torch.inference_mode()
def test_paired_suffix_special(kernel, gb10, same, case):
    layer = _module(kernel)
    cap = 16384
    args = _inputs(kernel, cap, 16)
    q, k, v, p, mask, bad = args
    p.copy_(torch.arange(8191, 8207, device=p.device))
    mask[:, 128:384] = False
    if case == "inf-value":
        v[:, :, 193] = torch.inf
    elif case == "nan-key":
        k[:, :, 377] = torch.nan
    elif case == "nan-query":
        q[1] = torch.nan
    elif case == "hidden":
        mask.zero_()
    elif case == "zero":
        k.mul_(0.0)
        v.mul_(0.0)
    elif case == "overflow":
        q[::2] = 2.0**105
        k[:, :, 287] = 2.0**45
    elif case == "future":
        # Row zero must not multiply a future NaN by a zero probability.
        k[:, :, 8192] = torch.nan
        v[:, :, 8192] = torch.nan
        mask[:, 8192] = True
    kernel.watch.mark(k, v, bad, None, cap)
    baseline = layer.attend(*args)
    with kernel.paired_suffix() as seen:
        got = layer.attend(*args)
    assert seen == [cap]
    same(got, baseline)
    same(got, kernel.causal.attend(q, k, v, p, mask))
    if case == "future":
        assert torch.isfinite(got[0]).all()
        assert torch.isnan(got[1]).any()


@torch.inference_mode()
def test_paired_suffix_guards(kernel, gb10, same):
    layer = _module(kernel)
    cap = 4096
    args = _inputs(kernel, cap, 16)
    q, k, v, p, m, bad = args
    base = layer.attend(*args)
    physical = torch.empty_like(k)
    kernel.watch._write(physical, k)
    with kernel.paired_suffix() as seen:
        with kernel.paired_suffix() as inner:
            same(layer.attend(q, physical, v, p, m, bad, striped=True), base)
            assert layer.attend(q.float(), *args[1:]) is None
            small = _inputs(kernel, cap, 8)
            assert layer.attend(*small) is not None
            assert inner == []
        with (
            patch.object(layer, "qualified", lambda name, _: name == "suffix"),
            pytest.raises(RuntimeError, match="failed qualification"),
        ):
            layer.attend(*args)
        assert seen == []
        same(layer.attend(*args), base)
        assert seen == [cap]
    f = layer.membership._loaded(q.device)
    with pytest.raises(ValueError, match="16 queries"):
        layer._apply(f, *small, paired=True)
    with pytest.raises(ValueError, match="unstriped"):
        layer._apply(f, *args, paired=True, striped=True)
    assert layer._paired.get() is None
