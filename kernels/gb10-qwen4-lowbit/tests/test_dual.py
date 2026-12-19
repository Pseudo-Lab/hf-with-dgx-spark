"""Check dynamic projection widths, aligned scale pairs, and CUDA replay."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch


def test_plans(kernel):
    import generate

    d = import_module(kernel.__name__ + ".dual")
    assert len(set(d.NAMES)) == 10
    for k, widths in ((2048, range(2, 9)), (4096, (3, 5, 6)), (8192, ())):
        for n in range(18):
            assert d.supports(torch.empty((n, 1, k))) is (n in widths)
    with pytest.raises(ValueError, match="qualified"):
        d.project(None, torch.zeros(2, 2048), None)
    with pytest.raises(ValueError, match="rust-dual-attn"):
        generate.options(
            kernel,
            SimpleNamespace(_gb10_dense="extended"),
            SimpleNamespace(engine="stream", rust_dual_attn=True),
        )


@pytest.mark.parametrize("k", (2048, 4096))
def test_scale_order(kernel, k, same):
    d = import_module(kernel.__name__ + ".dual")
    scales = torch.arange(32 * k // 128).view(2, 16, k // 128).half()
    pairs = d.pack_scales(scales, k)
    assert pairs.shape == (16, k // 256, 2, 2) and pairs.data_ptr() % 8 == 0
    for row in range(32):
        same(pairs[row // 2, :, row % 2].flatten(), scales.flatten(0, 1)[row])


def test_output_choice(kernel, monkeypatch):
    target = import_module(kernel.__name__ + ".target")
    calls = []
    runner = SimpleNamespace(
        rust_dual_attn=True, rust_byte_attn=False, rust_int8=True, front=object()
    )
    runner.signed = type(
        "Tables", (), {"pair": lambda self, w: w, "__getitem__": lambda self, w: w}
    )()
    for mod in (target.dual, target.signed, target.pairs):
        monkeypatch.setattr(
            mod, "project", lambda binding, x, w, mod=mod: calls.append(mod)
        )
    for n in range(1, 17):
        x = torch.empty(n, 4096)
        target._attention(runner, SimpleNamespace(packed=object()), x)
        want = (
            target.dual
            if n in (3, 5, 6)
            else (target.signed if target.signed.supports(x) else target.pairs)
        )
        assert calls.pop() is want


@pytest.mark.parametrize("name", ("qkv", "query", "out"))
def test_dual_replay(gb10, same, name):
    d = import_module(gb10.__name__ + ".dual")
    device = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(device)
    from cuda.bindings import driver as cu

    assert d._check(int(cu.cuCtxGetCurrent()[1]), device.index)
    s = d.signed
    shapes = {"qkv": (s.Q, s.Z), "query": (s.Q,), "out": (s.OUT,)}[name]
    k = shapes[0][-1]
    pairs = []
    refs = []
    for shape in shapes:
        w = s.symmetric.Symmetric(shape, device)
        w.low.random_(-128, 128)
        w.scale.uniform_(0.0001, 0.15)
        w.low[0, 0].zero_()
        w.scale[0, 1].fill_(65504)
        w.scale[0, 2].fill_(2**-24)
        refs.append(w.reference().view(-1, k))
        s.symmetric.transform(w, fragments=False)
        pairs.append(d.Pair(s.Matrix(w, shape, device)))
    torch.cuda.synchronize()
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        for n in d.WIDTHS[k]:
            x = torch.randn(n, 1, k, device=device, dtype=torch.bfloat16)
            d.project(binding, x, *pairs)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                captured = d.project(binding, x, *pairs)
            results = captured if len(refs) == 2 else (captured,)
            for step in range(3):
                x.normal_()
                x[0, 0, ::7].fill_(-0.0)
                if step == 1:
                    x[-1] = x[0].neg()
                if step == 2:
                    x[1, 0, ::8] *= 2**13
                for dst in results:
                    dst.fill_(float("nan"))
                g.replay()
                for out, ref in zip(results, refs, strict=True):
                    expected = torch.cat(
                        [torch.nn.functional.linear(row, ref) for row in x.split(1)]
                    )
                    same(out, expected)
            del g
    stream.synchronize()
    with pytest.raises(ValueError, match="qualified"):
        d.project(binding, x.float(), *pairs)
    with pytest.raises(ValueError, match="qualified"):
        d.project(binding, x.squeeze(1).t().contiguous().t(), *pairs)
    if k == 4096:
        with pytest.raises(ValueError, match="qualified"):
            d.project(binding, x, pairs[0], pairs[0])
    pairs[0].scales[0].zero_()
    assert not pairs[0].ready()
    with pytest.raises(ValueError, match="Stale"):
        d.project(binding, x, *pairs)
