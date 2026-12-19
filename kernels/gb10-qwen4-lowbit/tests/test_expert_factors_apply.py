"""Treat both factor tensors as one logical update."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def fixture(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1])
    import expert_factors_apply as p

    d = SimpleNamespace(
        bits=3,
        cyclic=True,
        group=128,
        shape=(256, 2048, 512),
        scale=torch.tensor([1.0, 2.0]).half(),
        column=torch.tensor([3.0, 4.0]).half(),
    )
    values = {
        "joint": d.scale + 0.5,
        "joint_power": d.scale + 1,
        "column": d.column + 0.5,
    }
    row = {
        "values": {
            k: {
                "input": p.digest(d.column if k == "column" else d.scale),
                "output": p.digest(t),
            }
            for k, t in values.items()
        }
    }
    return p, d, values, row


@pytest.mark.parametrize("key", ("joint", "joint_power"))
def test_apply(fixture, key):
    p, d, v, r = fixture
    old = [d.column.data_ptr(), d.scale.data_ptr()]
    p.copy_factors(d, v, r, key)
    assert [d.column.data_ptr(), d.scale.data_ptr()] == old
    assert torch.equal(d.column, v["column"]) and torch.equal(d.scale, v[key])
    with pytest.raises(ValueError):
        p.copy_factors(d, v, r, key)


@pytest.mark.parametrize(
    "bad", ("swap", "nonfinite", "dtype", "shape", "packed", "column", "mode")
)
def test_reject(fixture, bad):
    p, d, v, r = fixture
    old = [d.column.clone(), d.scale.clone()]
    if bad == "swap":
        v["joint"] = v["joint_power"]
    if bad == "nonfinite":
        v["column"][0] = float("inf")
        r["values"]["column"]["output"] = p.digest(v["column"])
    if bad == "dtype":
        v["joint"] = v["joint"].view(torch.int16)
    if bad == "shape":
        v["column"] = v["column"].view(1, 2)
    if bad == "packed":
        d.fragment_words = True
    if bad == "column":
        v["column"][0] = 9
    with pytest.raises(ValueError):
        p.copy_factors(d, v, r, "no" if bad == "mode" else "joint")
    assert torch.equal(d.column, old[0]) and torch.equal(d.scale, old[1])
