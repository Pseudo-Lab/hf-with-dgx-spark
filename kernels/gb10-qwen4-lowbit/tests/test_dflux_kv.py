"""Check the compact draft cursor and scratch mapping independently of CUDA."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch


def test_compact_cursor(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import dflux as d

    p = object.__new__(d.DFlux)
    p.width = 8
    p.compact_kv = p.shared_graph = True
    p.cursor = torch.tensor([-1])
    p.graphs = {k: Mock() for k in (128, 256, 512, 1024, 2048)}
    p.predictions = {k: k for k in p.graphs}
    monkeypatch.setattr(d.Parallel, "prime", Mock())
    for start in (1, 127, 255, 501, 1021, 2039, 2048, 5):
        p.prime(None, torch.empty(1, start))
        end = start - 1
        assert p.cursor.item() == end == p._prefix
        while end < 2048:
            n = min(2048 - end, (end % 8) + 1)
            end += n
            assert p.predict(n) == next(k for k in p.graphs if k >= end)
        with pytest.raises(ValueError):
            p.predict(1)
        assert p._prefix == 2048
    for x in (0, -3, 2049, False, 2.5, None):
        with pytest.raises(ValueError):
            d._kv_limit(x)
    for n in range(1, 2049):
        assert d._kv_limit(n) == next(k for k in p.graphs if k >= n)
    with pytest.raises(ValueError):
        d.load_dflux(None, None, rust=Mock(), compact_kv=1)


def test_prefix_scratch(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import dflux as d

    p = object.__new__(d.DFlux)
    p.width = 8
    p.capacity = 2048
    p.shared_graph = p.compact_kv = True
    p.runner = Mock()
    p.cursor = p.position = p.h = p.tokens = None
    p.angles = Mock()
    p.context = Mock()
    for n in (
        1,
        121,
        127,
        128,
        129,
        255,
        256,
        257,
        509,
        512,
        513,
        1024,
        1025,
        2040,
        2048,
    ):
        keep = torch.zeros((1, 1, 1, 2056), dtype=torch.bool)
        keep[..., :n] = True
        keep[..., 2048:] = True
        monkeypatch.setattr(
            d, "_window", Mock(return_value=(torch.zeros(1, 8), None, None, keep))
        )
        cap = d._kv_limit(n)
        mask = p._block_inputs(cap)[-1]
        assert mask.shape == (1, 1, 1, cap + 8)
        assert (
            mask[..., :n].all() and mask[..., cap:].all() and mask.sum().item() == n + 8
        )
