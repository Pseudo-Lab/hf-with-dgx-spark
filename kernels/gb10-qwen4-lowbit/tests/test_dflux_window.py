"""Variable commits on one fixed-width CUDA Rust graph."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def test_cpu_window(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import dflux

    with pytest.raises(ValueError):
        dflux._window(torch.ones(1), torch.zeros(1), torch.ones(1, 8))
    probe = object.__new__(dflux.DFlux)
    probe.width = 8
    probe.graphs = {i: Mock() for i in range(1, 9)}
    probe.predictions = {i: (i, i + 3) for i in probe.graphs}
    for shared in (True, False):
        probe.shared_graph = shared
        for n in (0, 9, False, 2.0, None):
            with pytest.raises(ValueError):
                probe.predict(n)
        for n in range(1, 9):
            k = 1 if shared else n
            assert probe.predict(n) == probe.predictions[k]
    assert probe.graphs[1].replay.call_count == 9
    assert all(g.replay.call_count == 1 for i, g in probe.graphs.items() if i != 1)
    probe.shared_graph = True
    probe.cursor = torch.tensor([37])
    monkeypatch.setattr(dflux.Parallel, "prime", Mock())
    for n in (1, 45, 2048, 13):
        probe.prime(None, torch.empty(1, n))
        assert probe.cursor.item() == n - 1
    monkeypatch.setattr(
        dflux,
        "_window",
        Mock(return_value=(torch.arange(8).view(1, 8), "history", "query", "keep")),
    )
    probe.h = torch.randn(1, 8, 20)
    probe.position = probe.tokens = None
    probe.runner = SimpleNamespace(
        text=SimpleNamespace(embed_tokens=lambda noise: noise + 1)
    )
    probe.angles = lambda query: query
    probe.context = Mock()
    anchor, embedded, theta, keep = probe._block_inputs(1)
    probe.context.assert_called_once_with(probe.h, "history")
    assert anchor.tolist() == [[0]] and embedded.tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]
    assert theta == "query" and keep == "keep"


def oracle(end, last, row):
    end = max(1, min(end, 2048))
    n = max(1, min(end - max(0, last), 8))
    noise = [[row[n - 1]] + [248319] * 7]
    history = list(range(end - n, end)) + list(range(2048 + n, 2056))
    query = list(range(end, end + 8))
    keep = [True] * end + [False] * (2048 - end) + [True] * 8
    return (
        torch.tensor(noise),
        torch.tensor(history),
        torch.tensor(query),
        torch.tensor([[[keep]]]),
    )


def test_cuda_window(gb10, same):
    api = import_module(gb10.__name__ + ".dflux")
    position = torch.ones(1, dtype=torch.long, device="cuda")
    cursor = torch.zeros_like(position)
    tokens = torch.ones(1, 8, dtype=torch.long, device="cuda")
    buffers = [position, cursor, tokens]
    api._window(*buffers)
    graph = torch.cuda.CUDAGraph()
    mark = api.checks._CAPTURING.set(True)
    try:
        with torch.cuda.graph(graph):
            outputs = api._window(*buffers)
    finally:
        api.checks._CAPTURING.reset(mark)
    cases = [
        (0, 1),
        (0, 2048),
        (2048, 0),
        (12, 12),
        (-(1 << 63), (1 << 63) - 1),
        ((1 << 63) - 1, -(1 << 63)),
    ]
    for end in (8, 37, 255, 256, 1024, 2047, 2048):
        cases.extend((end - n, end) for n in range(1, 9))
    for use_graph in (False, True):
        for i, (last, end) in enumerate(cases):
            position.fill_(end)
            cursor.fill_(last)
            row = list(range(i * 9, i * 9 + 8))
            tokens.copy_(torch.tensor([row]))
            if use_graph:
                for t in outputs:
                    if t.dtype == torch.bool:
                        t.logical_not_()
                    else:
                        t.fill_(-1)
                graph.replay()
                got = outputs
            else:
                got = api._window(*buffers)
            for a, b in zip(got, oracle(end, last, row), strict=True):
                same(a.cpu(), b)
            assert position.item() == end and tokens.tolist() == [row]
            assert cursor.item() == max(1, min(2048, end))
    cursor.zero_()
    tokens.copy_(torch.arange(8).view(1, 8))
    for n in [1, 8, 3, 6, 2, 7, 5, 4] * 4:
        position.copy_(cursor).add_(n)
        graph.replay()
        assert outputs[0][0, 0].item() == n - 1
    for i in range(3):
        for invalid in (
            buffers[i].int(),
            buffers[i].cpu(),
            torch._neg_view(buffers[i]),
            buffers[i].unsqueeze(0),
        ):
            altered = buffers.copy()
            altered[i] = invalid
            with pytest.raises(ValueError):
                api._window(*altered)
    for alias in (position, tokens[0, :1], tokens[0, 7:]):
        with pytest.raises(ValueError):
            api._window(position, alias, tokens)
    with pytest.raises(ValueError):
        api._window(position, cursor, tokens.expand(8, 8)[0:1, :1].expand(1, 8))
