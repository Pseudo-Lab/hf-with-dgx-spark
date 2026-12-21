"""Fresh mixed-length DeltaNet. Compare bytes against isolated requests."""

from importlib import import_module
from pathlib import Path

import pytest
import torch

from kernels import get_local_kernel


def same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def test_geometry(kernel):
    chunk = import_module(kernel.__name__ + ".prefill_chunk")
    sample = (33, 65, 64, 128)
    assert chunk._pack(sample) is None
    assert chunk._pack(sample, quartet=True) == (
        [0, 33, 0, 33, 65, 1, 98, 64, 3, 162, 128, 4],
        6,
    )
    assert chunk._pack(sample * 2)[1] == 12
    for sizes in ((), sample * 3, sample + (33,)):
        assert chunk._pack(sizes, quartet=True) is None
    for bad in (None, False, True, 32, 129, 33.0, -1):
        assert chunk._pack((bad,) + sample + sample[:3]) is None
    with pytest.raises(ValueError, match="quartet"):
        chunk._pack(sample, quartet=1)
    layout = chunk.Rows(torch.zeros(12), 6, (0, 64, 192, 256), sample)
    with pytest.raises(ValueError, match="different"):
        chunk.run(
            None, None, None, None, tuple(reversed(sample)), None, None, None, layout
        )


def modules(gb10):
    chunk = import_module(gb10.__name__ + ".prefill_chunk")
    attention = get_local_kernel(
        Path(__file__).resolve().parents[2] / "gb10-qwen4-attention" / "build"
    )
    dev = torch.device("cuda", torch.cuda.current_device())
    short, conv, prefill = [
        import_module(attention.__name__ + "." + name)
        for name in ("short_prefill", "conv", "prefill")
    ]
    return chunk, dev, attention.tables.lookup(dev)[0], short, conv, prefill


# Exercise each length in a mixed layout. The two final packs probe
# regular widths and no holes at the upper and lower allocation bounds.
ALL = tuple(x for i in range(32) for x in (i + 33, 128 - i, i + 65))
PACKS = [ALL[i : i + 16] for i in range(0, 96, 16)]
PACKS.extend(
    [
        (64, 65, 33, 128),
        (65, 64) * 4,
        (33,) * 4,
        (128,) * 16,
        (128,) + (34,) * 7,
        (64,) + (65,) * 7,
    ]
)


@pytest.mark.parametrize("sizes", PACKS)
@pytest.mark.parametrize("edge", [False, True])
def test_packed(gb10, sizes, edge):
    chunk, device, table, short, conv, prefill = modules(gb10)
    layout = chunk.plan_rows(sizes, device, quartet=True)
    span, count = layout.span, layout.count
    assert count == sum((n + 63) // 64 for n in sizes)
    rng = torch.Generator(device=device).manual_seed(908 + sum(sizes) + int(edge))

    def sample(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=rng)

    x = sample(1, sum(sizes), 8192)
    g = -torch.rand(1, sum(sizes), 32, device=device, generator=rng) * 0.1
    b = sample(1, sum(sizes), 32).sigmoid()
    w = sample(8192, 4) * 0.07
    if edge:
        x[:, ::5] = -0.0
        x[:, 2::9] *= 2.0**-68
        x[:, :, 1::23] = 2.0**-132
        w[2::9, 1] = -0.0
        b[:, 2::3] = -0.0
        g[:, ::7] = -0.0
        g[:, 1::3] = -40.0
        # Adding two half-ULPs exposes the carry placement across lanes.
        for gs in g.split(sizes, dim=1):
            gs[:, :, 0] = 0.0
            gs[:, 0, 0] = -1.0
            gs[:, 32:34, 0] = -(2.0**-24)
    t = chunk._prepare(x, w, table, g, b, span, 128, count=count)
    cum, scale = short.rates_rows(g, b, span, count)
    out, state = short.dispatch_rows(t, cum, scale, span)
    fast, last = short.dispatch_rows(t, cum, scale, span, skip_zero=True)
    same(out, fast)
    same(state, last)
    flat, end = short.dispatch_rows(
        t, cum, scale, span, skip_zero=True, tokens=sum(sizes)
    )
    same(state, end)
    assert flat.shape == (1, sum(sizes), 32, 128) and flat.is_contiguous()
    assert state.isfinite().all() and out.isfinite().all()
    assert out.shape == (count, 64, 32, 128)
    assert state.shape == (len(sizes), 32, 128, 128)
    start = 0
    for i, (n, offset) in enumerate(zip(sizes, layout.starts, strict=True)):
        k = (n + 63) // 64
        j = offset // 64
        row = x[:, start : start + n]
        gs, bs = g[:, start : start + n], b[:, start : start + n]
        y = conv._run(row.transpose(1, 2), w, table).transpose(1, 2)
        same(cum[j : j + k].transpose(0, 2), prefill._cumulative(gs))
        for data, ref in ((t, y), (scale, bs)):
            values = data[j : j + k].flatten(0, 1)
            same(values[:n], ref[0])
            assert not values[n:].view(torch.uint8).any()
        q, key, v = [
            u.unflatten(-1, (-1, 128)) for u in y.split((2048, 2048, 4096), dim=-1)
        ]
        isolated, cache = prefill._chunk(q, key, v, gs, bs, None)
        same(out[j : j + k].flatten(0, 1)[:n], isolated[0])
        same(state[i], cache[0])
        same(flat[0, start : start + n], isolated[0])
        start += n


def test_invalid(gb10):
    chunk, dev, table, short, _, _ = modules(gb10)
    sizes = (33, 65, 64, 128)
    layout = chunk.plan_rows(sizes, dev, quartet=True)
    span, count = layout.span, layout.count
    g = torch.zeros((1, sum(sizes), 32), dtype=torch.float32, device=dev)
    b = g.bfloat16()
    for bad in (True, 3, 9, 6.0):
        with pytest.raises(ValueError, match="span"):
            short.rates_rows(g, b, span, bad)
    with pytest.raises(ValueError, match="span"):
        short.rates_rows(g, b, span[:-1], count)
    with pytest.raises(ValueError, match="coefficients"):
        short.rates_rows(g, b.float(), span, count)
    t = b.new_empty((count, 64, 8192))
    cum, scale = short.rates_rows(g, b, span, count)
    for val in (-1, True, sum(sizes) + 0.0, 4 * 33, 64 * count + 1):
        with pytest.raises(ValueError, match="token count"):
            short.dispatch_rows(t, cum, scale, span, skip_zero=True, tokens=val)
    with pytest.raises(ValueError, match="token count"):
        short.dispatch_rows(t, cum, scale, span, tokens=sum(sizes))
    with pytest.raises(ValueError, match="aligned"):
        short.dispatch_rows(t, cum, scale[:, :63], span)
    with pytest.raises(ValueError, match="contiguous"):
        chunk._prepare(t, b, table, g, b, span, 128, count=count)
