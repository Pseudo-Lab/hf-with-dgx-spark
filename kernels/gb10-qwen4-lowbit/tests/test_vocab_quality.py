"""Analytic importance and bitwise recovery across vocabulary layouts."""

from importlib import import_module

import pytest
import torch
import vocab_quality_run as study


def test_diagonal():
    g = torch.zeros(4, 2048, dtype=torch.bfloat16)
    assert torch.equal(study.importance(g.flatten()), torch.ones(2048))
    g[1, 0] = 2
    std = study.importance(g.flatten())
    assert (std[0] / std[1]).item() == pytest.approx(3.0**0.5)
    assert torch.equal(std, study.importance(g.flip(0).flatten()))
    g.fill_(-1.0)
    assert torch.equal(study.importance(g.flatten()), torch.full((2048,), 1 / 16))
    with pytest.raises(ValueError):
        study.importance(g.flatten().float())
    g[2, 3] = float("nan")
    with pytest.raises(ValueError):
        study.importance(g.flatten())


def test_error():
    x = torch.tensor([[1.0, -1.0]]).repeat(3, 1024)
    w = x.clone()
    w[:, ::2].zero_()
    assert study.error(w, x, torch.tensor([2.0, 1.0]).repeat(1024)) == [0.5, 0.8]


def test_projection(gb10, same):
    dense = import_module(gb10.__name__ + ".dense")
    src = torch.randn((2, 2560, 2048), device="cuda", dtype=torch.bfloat16)
    prior = study.importance(torch.randn(8192, device="cuda", dtype=torch.bfloat16))
    for t in (
        dense.pack(src, 4, group=32, prior=prior.expand(2, -1).contiguous()),
        dense.symmetric.pack(src),
    ):
        same(dense.unpack(t), t.reference())
        rows = torch.randn((1, 7, 2048), device="cuda", dtype=torch.bfloat16)
        layer = dense.PackedLinear(t)
        same(
            layer(rows), torch.nn.functional.linear(rows, t.reference().view(-1, 2048))
        )
