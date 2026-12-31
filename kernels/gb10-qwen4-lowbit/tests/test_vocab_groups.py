"""One compact output buffer for four 32-row W4 vocabulary groups."""

import importlib

import pytest
import torch


@pytest.mark.parametrize("n", [32, 64, 96, 128])
@pytest.mark.parametrize("singleton", [False, True])
def test_vocabulary_groups(gb10, same, n, singleton):
    pairs = importlib.import_module(gb10.__name__ + ".pairs")
    data = torch.randn(2, 2560, 2048, device="cuda", dtype=torch.bfloat16)
    data[..., ::31] = -0.0
    # Keep the extreme channels at the endpoints of the packer's domain.
    # Exercise rejected inputs separately, before any projection is run.
    data[:, 3, :].mul_(32).clamp_(-64, 64)
    data[:, 3, 1] = -64
    data[:, 3, 2] = 64
    if n == 32 and not singleton:
        data[0, 3, 2] = 65
        with pytest.raises(ValueError, match="at most 64"):
            gb10.pack(data, 4, group=32, starts=1, steps=2)
        data[0, 3, 2] = 64
    w = gb10.pack(data, 4, group=32, starts=1, steps=2)
    ref = w.reference().view(-1, 2048)
    x = torch.randn(n, 2048, device=data.device, dtype=data.dtype)
    x[::32].zero_()
    x[22::32].fill_(-0.0)
    x[31::32, ::3] *= 2**14
    binding = gb10.front.qualify(data.device)
    assert binding is not None
    with pytest.raises(ValueError):
        pairs._vocab4_groups(binding, x, w)
    gb10.lanes.transform(w)
    if singleton:
        x = x[:, None]

    def compute():
        return pairs._vocab4_groups(binding, x, w)

    def compare(y):
        direct = torch.cat([torch.nn.functional.linear(t, ref) for t in x.split(1)])
        groups = torch.cat([pairs._vocab32(binding, t, w) for t in x.split(32)])
        same(direct, groups)
        same(y, direct)
        assert y.shape == (*x.shape[:-1], 5120) and y.is_contiguous()

    with gb10.front.observe() as events:
        y = compute()
    assert events.count("vocab4_d32") == n // 32
    compare(y)
    if n == 128:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            compute()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        mark = gb10.checks._CAPTURING.set(True)
        try:
            with torch.cuda.graph(graph, stream=stream):
                out = compute()
        finally:
            gb10.checks._CAPTURING.reset(mark)
        for _ in range(2):
            x.normal_()
            graph.replay()
            compare(out)
    if n > 32:
        with pytest.raises(ValueError):
            pairs._vocab32(binding, x, w)
    for bad in (
        x[:-1],
        x.float(),
        x.cpu(),
        x.repeat_interleave(5, dim=0),
        torch._neg_view(x),
        x.reshape(n // 2, 2, 2048),
    ):
        with pytest.raises(ValueError):
            pairs._vocab4_groups(binding, bad, w)
