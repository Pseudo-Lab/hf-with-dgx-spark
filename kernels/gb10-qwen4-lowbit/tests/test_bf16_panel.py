"""Lossless linked projections keep 16-row boundaries and full BF16 bit patterns."""

from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import bf16_panel, front, target

    return bf16_panel, front, target


def test_scope(api):
    panel, front, target = api
    assert not front._LINKED_BF16.get()
    with pytest.raises(TypeError), front.linked_bf16(1):
        pytest.fail("Accepted non-boolean")
    with front.linked_bf16():
        with front.linked_bf16(False):
            assert not front._LINKED_BF16.get()
        assert front._LINKED_BF16.get()
        with pytest.raises(ValueError, match="Linked BF16"):
            target.Block(NS(), 128, ())
    assert not front._LINKED_BF16.get()
    with pytest.raises(ValueError):
        panel._project(None, torch.empty(128, 1, 2048), object())
    with pytest.raises(ValueError):
        panel._join([torch.zeros(16, 1, 1, dtype=torch.bfloat16)] * 7)
    with pytest.raises(ValueError):
        panel._join([torch.zeros(16, 1, 1)] * 8)


def test_literal_bounds(api):
    panel, _, _ = api
    t = NS(high=torch.zeros(32, 7, dtype=torch.int32), literals=torch.empty(1, 16))
    tags = t.high.view(-1, 224)
    tags[0, 191] = -1
    tags[0, 192] = -(1 << 24)
    tags[0, 193] = -(1 << 24) - 1
    assert panel._tags(t)
    tags[0, 223] = -(1 << 24) + 1
    assert not panel._tags(t)
    tags[0, 223] = 0
    t.literals = t.literals[:0]
    assert not panel._tags(t)


def test_layout_scope(api):
    panel, front, _ = api
    f = front._BF16_PANEL
    assert f.get() == "standard"
    for invalid in ("other", None, 1):
        with pytest.raises(ValueError), front.linked_bf16(layout=invalid):
            pytest.fail("Accepted invalid panel")
    for layout in ("compact", "prepared"):
        with pytest.raises(ValueError), front.linked_bf16(False, layout=layout):
            pytest.fail("Accepted disabled panel")
        with front.linked_bf16(layout=layout):
            assert f.get() == layout
            with front.linked_bf16(False):
                assert f.get() == "standard"
            assert f.get() == layout
        assert f.get() == "standard"
    assert panel._PREPARED_BYTES == 2516582400
    assert panel._PLANS["prepared"]["joint"] == (1, 8, 3)
    for layouts in panel._PLANS.values():
        for role, (groups, warps, shift) in layouts.items():
            for rows in {"joint": (8192, 4096), "query": (8192,), "out": (2048,)}[role]:
                assert rows % (8 << shift) == 0
                assert rows * (8 // groups) % (8 * warps) == 0


@torch.inference_mode()
def test_prepared_order(api, monkeypatch):
    panel, _, _ = api

    class Matrix:
        def __init__(self):
            self.raw = (
                torch.arange(65536, dtype=torch.int32)
                .short()
                .view(torch.bfloat16)
                .view(1, 32, 2048)
            )
            self.packed = NS(restore=lambda: self.raw, shape=self.raw.shape)
            self.out_features, self.in_features = self.raw.shape[-2:]

    op = Matrix()
    device = op.raw.device
    monkeypatch.setattr(panel, "_PREPARED_BYTES", op.raw.nbytes)
    runner = NS(tensors=())
    cache = panel._prepare(runner, [op])
    assert panel._prepare(runner, [op]) is cache and len(runner.tensors) == 1
    table = cache.get(op, device)
    assert not table.is_inference()
    # Exercise every BF16 encoding, including both zeroes and all NaN payloads.
    u = torch.arange(65536)
    row, col = u // 2048, u % 2048
    offset = (
        (
            (((row // 8 * 16 + col // 128) * 4 + (row % 8) // 2) * 2 + row % 2) * 16
            + col % 16
        )
        * 4
        + (col % 128) // 32
    ) * 2 + (col % 32) // 16
    assert torch.equal(table.view(torch.int16).flatten()[offset], u.short())
    with pytest.raises(ValueError):
        cache.get(Matrix(), device)
    with pytest.raises(ValueError):
        panel._Prepared([op, op])
    with pytest.raises(RuntimeError):
        panel._prepare(runner, [Matrix()])
    with pytest.raises(ValueError):
        cache.get(op, torch.device("meta"))
    _, _, _, ptr, stamp = runner.tensors[0]
    table.fill_(0)
    assert table.data_ptr() == ptr and table._version != stamp


@pytest.mark.parametrize("indexed", [False, True])
def test_causal_boundaries(api, monkeypatch, indexed):
    panel, front, target = api
    runner = NS(prefixes={3: object()}, front=object(), rust_int8=False)
    layer = NS(
        attn_hyper_connection=None,
        linear_attn=NS(in_proj_qkv=object(), in_proj_z=object(), out_proj=object()),
        self_attn=NS(q_proj=object(), o_proj=object()),
    )
    data = torch.arange(128, dtype=torch.bfloat16).view(128, 1, 1)
    spans = data.split(16)
    calls = []

    def record(binding, x, *ops, prepared=None):
        assert prepared is None
        assert binding is runner.front and x.size(0) == 128
        calls.append(ops)
        return tuple(x + j + 1 for j in range(len(ops)))

    monkeypatch.setattr(panel, "_project", record)
    monkeypatch.setattr(target, "_mixed_residual", lambda runner, op, xs: (xs, xs))
    i = 3 if indexed else 2
    with front.linked_bf16():
        a = list(
            target._linked_inputs(
                runner, layer, i, spans, None, None, 32, rust_mixer=True
            )
        )
        assert len(a) == 8 and len(calls) == 1
        assert all(len(y) == (1 if indexed else 2) for _, _, _, y in a)
        b = list(
            target._linked_outputs(runner, layer, i, [(x, y[0], f) for x, _, f, y in a])
        )
        assert len(b) == 8 and len(calls) == 2
        assert torch.equal(torch.cat([y for _, y, _ in b]), data + 2)
        if not indexed:
            assert torch.equal(torch.cat([y[1] for _, _, _, y in a]), data + 2)


@pytest.mark.parametrize("mode", ["joint", "query", "out"])
@pytest.mark.parametrize("layout", ["standard", "compact", "prepared"])
@torch.inference_mode()
def test_device(gb10, mode, layout):
    from importlib import import_module

    panel = import_module(gb10.__name__ + ".bf16_panel")
    qkv = panel.qkv
    device = torch.device("cuda", torch.cuda.current_device())
    binding = qkv.qualify(device, projections=True)
    assert binding is not None
    k = 4096 if mode == "out" else 2048
    ops = []
    raw = []
    for name in {
        "joint": ["in_proj_qkv", "in_proj_z"],
        "query": ["q_proj"],
        "out": ["o_proj"],
    }[mode]:
        cls = qkv.QKV if name == "in_proj_qkv" else qkv.Projection
        w = torch.randn(
            qkv.EXTRA.get(name, qkv.QKV.shape), dtype=torch.bfloat16, device=device
        )
        # Force literal escapes while keeping the products finite.
        w.view(-1, k)[::16, ::3] *= 2.0**-66
        weight = cls(w, binding)
        assert weight.tiles.literals.size(0) and panel._tags(weight.tiles)
        ops.append(panel.PackedLinear(weight))
        raw.append(w.view(-1, k))
    x = torch.randn(128, 1, k, dtype=torch.bfloat16, device=device)
    x[0].zero_()
    x[31::32].fill_(-0.0)
    x[45] *= 2.0**-123
    x[96] *= 2.0**73
    with panel.front.linked_bf16(layout=layout):
        prepared = panel._Prepared(ops) if layout == "prepared" else None
        with panel.front.observe() as calls:
            got = panel._project(binding, x, *ops, prepared=prepared)
        stem = "bf16_" + ("" if layout == "standard" else layout + "_")
        assert calls == [stem + mode + "128"]
        if prepared is not None:
            with pytest.raises(ValueError, match="Missing prepared"):
                panel._project(binding, x, *ops)
            with panel.front.linked_bf16(), pytest.raises(ValueError):
                panel._project(binding, x, *ops, prepared=prepared)
    for out, w in zip(got, raw, strict=True):
        want = torch.cat([torch.nn.functional.linear(row, w) for row in x.split(1)])
        assert torch.equal(out.view(torch.int16), want.view(torch.int16))
    with pytest.raises(ValueError):
        panel._project(binding, x[:-1], *ops)
    with pytest.raises(ValueError):
        panel._project(binding, x, ops[0], ops[0])
    with pytest.raises(ValueError):
        panel._project(binding, x, ops[0].train())
