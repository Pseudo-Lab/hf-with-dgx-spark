"""Test the scratch lifetime, mode guards, dispatch and paired measurement rules."""

import importlib
from types import SimpleNamespace as Obj

import pytest
import torch

import expert_pages_check as pages
import generate
import pinned_import_check as check


@pytest.mark.parametrize("bad", [0, 1, None, "read"])
def test_guards(kernel, bad):
    with pytest.raises(ValueError, match="pinned_experts"):
        kernel.load_lossless("unused", mapped_pack=True, pinned_experts=bad)
    with pytest.raises(ValueError, match="pinned_experts"):
        kernel.load_lossless("unused", pinned_experts=True)


def test_prepare():
    a = Obj(
        pinned_experts=True,
        mapped_pack=False,
        root="unused",
        cached=None,
        profile="lossless-plus",
    )
    api = Obj(load_lossless=lambda root, **kw: kw)
    with pytest.raises(ValueError, match="mapped-pack"):
        generate.prepare(api, a)
    a.mapped_pack = True
    d = generate.prepare(api, a)
    assert d == {
        "pinned_experts": True,
        "mapped_pack": True,
        "rust_pack": True,
        "dense": "extended",
        "direct_read": None,
    }
    for a.profile, a.cached in (("channel4", None), ("lossless-plus", "file")):
        with pytest.raises(ValueError):
            generate.prepare(api, a)


def test_schedule():
    rows = []
    for i in range(80):
        order = pages.order(i, pages.PAIRED)
        assert order == order[::-1] and len(order) == 8
        for j, k in enumerate(order):
            rows.append((i, j, {"path": k, "total_ns": 100 if k.isupper() else 80}))
    for mode, row in check.gains(rows).items():
        assert mode in ("C", "D") and row["pairs"] == row["wins"] == 160
        assert row["speedup"] == 1.25 and row["saved_fraction"] == pytest.approx(0.2)
    for delta in (rows[:-1], rows + [rows[1]]):
        with pytest.raises(ValueError):
            check.gains(delta)


def test_own_staging(gb10, monkeypatch):
    m = importlib.import_module(gb10.__name__ + ".mapped_pack")
    dev = torch.device("cuda", torch.cuda.current_device())
    fn = m.pack_lossless.binding(dev)
    p = m.pack_lossless._PinnedInput
    for n in (0, 1, -128, (1 << 25) + 128):
        with pytest.raises(ValueError):
            p(n, dev)
    x = p(128, dev)
    assert x.data_ptr() == x.host.data_ptr()
    table = m.lossless.Verbatim((1, 1, 128), dev)
    buffers = table.low, table.high, table.tags
    # Even a pinned CPU tensor must not reach the regular CUDA API.
    with pytest.raises(ValueError, match="device"):
        m.pack_lossless.write(x.host, *buffers, 0, fn)
    with pytest.raises(ValueError, match="fenced"):
        m.pack_lossless.write(x, *buffers, 0, fn)
    old = x.host
    x.host = torch.empty_like(old)
    with pytest.raises(RuntimeError, match="Changed"):
        m.pack_lossless._validate(x, *buffers, 0)
    shape = (1, 3, 128)
    monkeypatch.setattr(m, "PROJECTIONS", (shape,))
    monkeypatch.setattr(m.pack_lossless, "PIECE", 256)
    with pytest.raises(ValueError, match="segments"):
        m._encode(torch.zeros(shape, dtype=torch.bfloat16), dev, fn, pinned=True)


@pytest.mark.parametrize("kind", ["wrong-type", "nonmatching-address"])
def test_fail_closed(gb10, monkeypatch, kind):
    from cuda.bindings import driver as cu

    m = importlib.import_module(gb10.__name__ + ".pack_lossless")
    dev = torch.device("cuda", torch.cuda.current_device())
    result = cu.CUresult.CUDA_SUCCESS
    if kind == "wrong-type":
        monkeypatch.setattr(
            cu,
            "cuPointerGetAttribute",
            lambda *args: (result, cu.CUmemorytype.CU_MEMORYTYPE_DEVICE),
        )
    else:
        monkeypatch.setattr(
            cu, "cuMemHostGetDevicePointer", lambda ptr, flags: (result, ptr + 256)
        )
    with pytest.raises(RuntimeError, match="(CUDA host|identical device)"):
        m._PinnedInput(128, dev)
