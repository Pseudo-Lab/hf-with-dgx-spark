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
