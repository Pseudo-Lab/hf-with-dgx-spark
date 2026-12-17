"""Bitwise gate for Rust DeltaNet A/B and the reusable packed coefficients."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch


def test_roundtrip(kernel, same):
    mod = import_module(kernel.__name__ + ".delta")
    # All 65536 bit patterns, including both zeroes, subnormals and NaNs.
    a = (
        torch.arange(-32768, 32768, dtype=torch.int16)
        .view(torch.bfloat16)
        .view(32, 2048)
    )
    packed = mod._pack(a)
    assert packed.shape == (32, 8, 32, 8) and packed.is_contiguous()
    same(packed[17, 3, 20], a[17, 3 * 256 + 20 : 4 * 256 : 32])
    same(mod._restore(packed), a)
    with pytest.raises(ValueError, match="BF16"):
        mod._validate(a.float(), (32, 2048), a.device, 2)
    with pytest.raises(ValueError, match="qualified"):
        mod.Rows(a, a, None)


def test_options(kernel):
    import generate

    with pytest.raises(ValueError, match="DeltaNet"):
        generate.options(
            kernel,
            SimpleNamespace(_gb10_dense="extended"),
            SimpleNamespace(engine="classic", rust_delta=True),
        )


@pytest.mark.parametrize("engine,batch", [("classic", 1), ("stream", 2)])
def test_scan_options(kernel, engine, batch):
    import generate

    with pytest.raises(ValueError, match="Fused DeltaNet"):
        generate.options(
            kernel,
            SimpleNamespace(_gb10_dense="extended"),
            SimpleNamespace(engine=engine, batch_size=batch, fused_delta_prepare=True),
        )
    with pytest.raises(ValueError, match="Pipelined QSA"):
        generate.options(
            kernel,
            SimpleNamespace(_gb10_dense="extended"),
            SimpleNamespace(engine=engine, batch_size=batch, pipelined_qsa=True),
        )
    with pytest.raises(ValueError, match="Rust scan"):
        generate.options(
            kernel,
            SimpleNamespace(_gb10_dense="extended"),
            SimpleNamespace(engine=engine, batch_size=batch, rust_scan=True),
        )


def _op(a, b):
    op = torch.nn.Module()
    op.in_proj_a = SimpleNamespace(weight=a)
    op.in_proj_b = SimpleNamespace(weight=b)
    return op


def _sample(n):
    return torch.randn(n, 2048, dtype=torch.bfloat16, device="cuda")


def _expected(x, a, b):
    return torch.stack(
        [
            torch.cat([torch.nn.functional.linear(row, w) for row in x.split(1)])
            for w in (a, b)
        ],
        1,
    )


def test_every_width(gb10, same):
    mod = import_module(gb10.__name__ + ".delta")
    small = import_module(gb10.__name__ + ".small")
    a, b, x = _sample(32) / 64, _sample(32) / 64, _sample(16)
    a[0].zero_()
    a[1].fill_(-0.0)
    a[2, 0::32] = 2**10
    a[2, 1::32] = -(2**10)
    b[2] *= 2**-90
    b[3] *= 2**50
    x[0].fill_(1)
    x[1].fill_(-0.0)
    x[2, 1::32] = x[2, 0::32]
    op = _op(a, b)
    rows = mod.Rows(a, b, mod.qualify(x.device))
    gold = _expected(x, a, b)
    assert rows.nbytes == 262144 and rows.ready()
    for t, w in zip(rows.words, (a, b), strict=True):
        same(mod._restore(t), w)
    with mod.front.observe() as hits:
        for n in range(1, 17):
            same(rows.project(x[:n]), gold[:n])
            same(rows.project(x[:n, None, :]), gold[:n])
            same(small.coefficients(op, x[:n]), gold[:n])
    assert hits == ["delta_ab"] * 32
    for invalid in (
        x[:0],
        _sample(17),
        x.t(),
        x[:, ::2],
        x[None, :],
        x[0],
        x.float(),
        x.cpu(),
        torch._neg_view(x),
    ):
        with pytest.raises(ValueError):
            rows.project(invalid)
    with pytest.raises(ValueError):
        mod.Rows(a, b[:, ::2], rows.binding)
    with pytest.raises(ValueError):
        mod.Rows(a.float(), b, rows.binding)
    rows.words[0].zero_()
    assert not rows.ready()
    with pytest.raises(ValueError, match="storage"):
        rows.project(x)


def test_replay(gb10, same):
    mod = import_module(gb10.__name__ + ".delta")
    a, b, x = _sample(32), _sample(32), _sample(8)
    rows = mod.Rows(a, b, mod.qualify(x.device))
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    capture = mod.checks._CAPTURING
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        rows.project(x)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph, stream=stream):
        with pytest.raises(ValueError):
            rows.project(x)
        mark = capture.set(True)
        try:
            y = rows.project(x)
        finally:
            capture.reset(mark)
    for _ in range(3):
        x.normal_()
        y.fill_(float("nan"))
        graph.replay()
        same(y, _expected(x, a, b))


def test_tables_pin_source_and_reject_stale_copies(gb10):
    mod = import_module(gb10.__name__ + ".delta")
    with torch.inference_mode(False):
        a, b = _sample(32), _sample(32)
    layers = [
        SimpleNamespace(layer_type="linear_attention", linear_attn=_op(a, b))
        for _ in range(30)
    ]
    text = SimpleNamespace(embed_tokens=SimpleNamespace(weight=a), layers=layers)
    tables = mod.Tables(text)
    assert tables.ready() and tables.nbytes == 7864320
    op = layers[0].linear_attn
    op.in_proj_a.weight = a.clone()
    assert not tables.ready()
    op.in_proj_a.weight = a
    assert tables.ready()
    b.zero_()
    assert not tables.ready()
    layers[-1] = layers[0]
    with pytest.raises(ValueError, match="30 independent"):
        mod.Tables(text)
