"""Cross-request isolation, exact padding and launch guards for eager DeltaNet."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from kernels import get_local_kernel


@pytest.mark.parametrize(
    "sizes,width",
    [
        ([33] * 8, 64),
        ([33, 64] * 8, 64),
        ([65, 128] * 4, 128),
        ([128] * 16, 128),
        ([32] * 8, None),
        ([129] * 8, None),
        ([65] * 7, None),
        ([65] * 9, None),
        ([64, 65] * 4, None),
        ([True] * 8, None),
        ([33.0] * 8, None),
        ([], None),
    ],
)
def test_span(kernel, sizes, width):
    chunk = import_module(kernel.__name__ + ".prefill_chunk")
    assert chunk.width_for(sizes) == width
    if width is None:
        assert chunk.plan(sizes, None) is None


def test_quartet(kernel):
    chunk = import_module(kernel.__name__ + ".prefill_chunk")
    for sizes, width in (
        ([33, 46, 59, 64], 64),
        ([65, 92, 107, 128], 128),
        ([64, 65, 66, 67], None),
        ([31] * 4, None),
        ([128] * 3, None),
        ([True, 33, 34, 35], None),
    ):
        assert chunk.width_for(sizes) is None
        assert chunk.width_for(sizes, quartet=True) == width
    with pytest.raises(ValueError, match="boolean"):
        chunk.width_for([64] * 4, quartet=1)


def test_switch(kernel, monkeypatch):
    batch = import_module(kernel.__name__ + ".batch")
    join = import_module(kernel.__name__ + ".prefill_join")
    worker = SimpleNamespace(
        runner=object(),
        width=32,
        _prefill_groups={},
        _prefill_qualified=True,
        _prompt_projections=None,
    )
    for n in (4, 12, 32):
        with pytest.raises(ValueError):
            batch.Batch.set_prefill_group(worker, n, projections="chunk")
    monkeypatch.setattr(batch, "_available", lambda r: None)
    monkeypatch.setattr(batch, "_wide_ready", lambda r: None)
    monkeypatch.setattr(
        join,
        "Projections",
        lambda r, cuts, chunks=False: SimpleNamespace(
            cuts=cuts, exact=False, chunks=chunks
        ),
    )
    called = []
    monkeypatch.setattr(
        batch.prefill_group,
        "qualify",
        lambda group, projections: called.append(projections.chunks),
    )
    for mode in ("cut", "chunk", "chunk", "cut"):
        batch.Batch.set_prefill_group(worker, 8, projections=mode)
        assert worker._prompt_projections.chunks == (mode == "chunk")
    assert called == [False, True, False]


def equal(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def execute(prefill, t, decay, scale):
    q, k, v = [u.unflatten(-1, (-1, 128)) for u in t.split((2048, 2048, 4096), dim=-1)]
    return prefill._chunk(q, k, v, decay, scale, None)


@pytest.mark.parametrize("rows", [4, 8, 16])
@pytest.mark.parametrize(
    "sizes", [(33, 35, 43, 38, 56, 59, 63, 64), (65, 66, 96, 97, 107, 115, 127, 128)]
)
@pytest.mark.parametrize("edge", [False, True])
def test_exact(gb10, rows, sizes, edge):
    chunk = import_module(gb10.__name__ + ".prefill_chunk")
    attention = get_local_kernel(
        Path(__file__).resolve().parents[2] / "gb10-qwen4-attention" / "build"
    )
    prefill = import_module(attention.__name__ + ".prefill")
    conv = import_module(attention.__name__ + ".conv")
    sizes = sizes[::3] + (sizes[-1],) if rows == 4 else sizes * (rows // 8)
    device = torch.device("cuda", torch.cuda.current_device())
    table = attention.tables.lookup(device)[0]
    span, width = chunk.plan(sizes, device, quartet=rows == 4)
    x = torch.randn(1, sum(sizes), 8192, dtype=torch.bfloat16, device=device)
    g = -torch.rand(1, sum(sizes), 32, dtype=torch.float32, device=device) * 0.1
    beta = torch.randn(1, sum(sizes), 32, dtype=x.dtype, device=device).sigmoid()
    w = torch.randn(8192, 4, dtype=x.dtype, device=device) * 0.07
    if edge:
        x[:, ::7] = -0.0
        x[:, 3::11] *= 2.0**-68
        x[:, :, 2::31] = 2.0**-132
        w[1::5, 0] = -0.0
        beta[:, ::9] = 0
        beta[:, 2::3] = -0.0
        g[:, ::6] = -0.0
        g[:, 1::2] = -40.0
    short = import_module(attention.__name__ + ".short_prefill")
    t = chunk._prepare(x, w, table, g, beta, span, width)
    cum, scale = short.rates(g, beta, span, width)
    output, state = short.dispatch(t, cum, scale)
    assert output.isfinite().all() and state.isfinite().all()
    start = 0
    for i, n in enumerate(sizes):
        hidden = x[:, start : start + n]
        gs = g[:, start : start + n]
        bs = beta[:, start : start + n]
        y = conv._run(hidden.transpose(1, 2), w, table).transpose(1, 2)
        equal(cum[i : i + 1], prefill._cumulative(gs))
        for buf, ref in ((t, y), (scale, bs)):
            equal(buf[i : i + 1, :n], ref)
            assert not buf[i, n:].view(torch.uint8).any()
        actual, cache = execute(prefill, y, gs, bs)
        equal(output[i : i + 1, :n], actual)
        equal(state[i : i + 1], cache)
        start += n
    with pytest.raises(ValueError, match="contiguous"):
        chunk._prepare(x, w.t().contiguous().t(), table, g, beta, span, width)
    with pytest.raises(ValueError, match="contiguous"):
        chunk._prepare(x, w, table, g, beta.float(), span, width)


@pytest.mark.parametrize("rows", [4, 8, 16])
@pytest.mark.parametrize("n", [33, 34, 64, 65, 128])
def test_half_ulp(gb10, rows, n):
    chunk = import_module(gb10.__name__ + ".prefill_chunk")
    dev = torch.device("cuda", torch.cuda.current_device())
    attention = get_local_kernel(
        Path(__file__).resolve().parents[2] / "gb10-qwen4-attention" / "build"
    )
    short = import_module(attention.__name__ + ".short_prefill")
    prefill = import_module(attention.__name__ + ".prefill")
    g = torch.zeros((1, rows * n, 32), dtype=torch.float32, device=dev)
    g[:, ::n] = -1
    g[:, 32::n] = -(2.0**-24)
    if n >= 34:
        g[:, 33::n] = -(2.0**-24)
    single = prefill._cumulative(g[:, :n]).expand(rows, -1, -1, -1)
    naive = prefill._cumulative(g.view(rows, n, 32))
    layout = chunk.plan([n] * rows, dev, quartet=rows == 4)
    got, _ = short.rates(g, g.bfloat16(), *layout)
    equal(single, got)
    assert (single != naive).sum().item() == (rows * 32 * 31 if 34 <= n <= 64 else 0)
    with pytest.raises(ValueError, match="coefficients"):
        short.rates(g, g, *layout)
    with pytest.raises(ValueError, match="coefficients"):
        short.rates(g, g.bfloat16(), layout[0], 96)


def test_stale(kernel):
    chunk = import_module(kernel.__name__ + ".prefill_chunk")
    cache = SimpleNamespace(
        get_recurrent_states_to_keep=lambda i: 0,
        get_recurrent_state=lambda i, state_idx: None,
        get_conv_state=lambda i, state_idx: object(),
    )
    with pytest.raises(ValueError, match="fresh"):
        chunk.run(
            None,
            SimpleNamespace(layer_idx=0),
            torch.empty(1, 33, 1),
            [SimpleNamespace(cache=cache)],
            [33],
            None,
            None,
            None,
            None,
        )
