"""W2/W3 scale fitting must reproduce every packed byte, including zero signs."""

from importlib import import_module

import pytest
import torch


def verify(api, same, x, bits, signed, search):
    tc = api.trellis
    n = len(x)
    truth = tc.Table(n, bits, x.device)
    actual = tc.Table(n + 3, bits, x.device)
    actual.scale.fill_(-2)
    actual.weight.fill_(57)
    actual.high.fill_(17)
    truth.fill(x, 0, signed_scales=signed, rust_table=False)
    with api.rust_ple_fit() as fits, api.rust_viterbi(search) as paths:
        actual.fill(x, 1, signed_scales=signed)
    chunks = (n + 2**18 - 1) // 2**18
    key = "trellis" if bits == 3 else "trellis2"
    names = {key + "_first": chunks * (1 + int(signed)), key + "_pos": chunks}
    if signed:
        names[key + "_neg"] = chunks
    assert fits == names
    expected = {f"survivor_ple{bits}": chunks * 2 * (1 + int(signed))}
    assert paths == (expected if search else {})
    for name, fill in (("weight", 57), ("high", 17), ("scale", -2)):
        a, b = getattr(truth, name), getattr(actual, name)
        if name == "high" and bits == 2:
            assert a.numel() == b.numel() == 0
            continue
        same(b[1 : n + 1], a)
        same(b[:1], torch.full_like(b[:1], fill))
        same(b[n + 1 :], torch.full_like(b[n + 1 :], fill))
    ids = torch.arange(0, n, step=max(1, n // 213), device=x.device)
    same(actual(ids + 1), truth.reference(ids))


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("signed", [True, False])
def test_ple_boundaries(gb10, same, bits, signed):
    d = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=d).manual_seed(1914)
    # Exercise every valid BF16 word twice, once shuffled. Include all-zero rows.
    raw = torch.arange(0x4281, device=d, dtype=torch.int32)
    words = torch.cat((raw, raw | 0x8000)).to(torch.int16)
    buf = words.repeat(4)[: 1024 * 128]
    for values, search in (
        (buf, False),
        (buf[torch.randperm(buf.numel(), device=d, generator=g)], True),
    ):
        verify(
            gb10, same, values.view(torch.bfloat16).view(-1, 128), bits, signed, search
        )
    for n in (2, 6, 12, 128, 1026):
        x = (torch.randn(n, 128, device=d, generator=g) * 0.016).bfloat16()
        x[0].zero_()
        x[-1].fill_(-0.0)
        verify(gb10, same, x, bits, signed, True)


@pytest.mark.parametrize("bits", [2, 3])
def test_multiple_chunks(gb10, same, bits):
    d = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=d).manual_seed(3115)
    x = torch.randn(2**18 + 2, 128, device=d, generator=g, dtype=torch.bfloat16)
    verify(gb10, same, x, bits, True, True)


def test_ple_opt_in(gb10, same):
    d = torch.device("cuda", torch.cuda.current_device())
    tc = gb10.trellis
    mod = import_module(gb10.__name__ + ".table_fit")
    x = torch.ones(8, 128, device=d, dtype=torch.bfloat16)
    a = tc.Table(8, 2, d)
    b = tc.Table(8, 2, d)
    assert not mod.active()
    with gb10.rust_ple_fit() as fits:
        with gb10.rust_ple_fit(False):
            assert not mod.active()
            a.fill(x, 0, signed_scales=True)
        assert mod.active()
        b.fill(x, 0, signed_scales=True, rust_table=False)
        assert not fits
        same(a.weight, b.weight)
        same(a.scale, b.scale)
        b.fill(x, 0, signed_scales=True)
        assert len(fits) == 3
    assert not mod.active()
    with pytest.raises(TypeError), gb10.rust_ple_fit(1):
        pass
    with pytest.raises(ValueError), gb10.rust_ple_fit():
        a.fill(-x * 65, 0)
    assert not mod.active()
    for bad in (1, 2.0, True, 4):
        with pytest.raises(ValueError):
            mod.solve(x, a.scale, a.centroids, bits=bad)
    with pytest.raises(ValueError):
        mod.solve(x, a.scale, a.centroids, signed_scales=1, bits=2)
    with pytest.raises(ValueError):
        mod.solve(x, a.scale, a.centroids, bits=3)
    with pytest.raises(ValueError):
        mod.solve(x[:, 0], a.scale, a.centroids, bits=2)
    for bad in (x[:-1], x.t().contiguous().t(), x._neg_view(), x.float()):
        with pytest.raises(ValueError):
            mod.solve(bad, a.scale, a.centroids, bits=2)


def test_ple_damaged_scale(gb10, monkeypatch):
    mod = import_module(gb10.__name__ + ".table_fit")
    d = torch.device("cuda", torch.cuda.current_device())
    original = mod.solve

    def faulty(*args, **kwargs):
        a, b, s = original(*args, **kwargs)
        s[0].neg_()
        return a, b, s

    mod.qualify.cache_clear()
    monkeypatch.setattr(mod, "solve", faulty)
    with pytest.raises(RuntimeError, match="changed packed"):
        mod.qualify(d, 2, True)
    assert mod.qualify.cache_info().currsize == 0


def test_all_w2_words(gb10, same):
    """Exercise every 8-symbol word in both sorted and permuted order.

    Construct the symbol plane directly. A Viterbi pass on random floats
    alone cannot guarantee coverage of every packed pair at a lane boundary.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(882)
    mod = import_module(gb10.__name__ + ".table_fit")
    tc = gb10.trellis
    n = 4096
    values = torch.arange(65536, device=device, dtype=torch.long)
    book = tc._book(2, device)
    x = torch.randn(n, 128, device=device, generator=gen, dtype=torch.bfloat16)
    init = x.float().square().mean(1).sqrt().half()

    def fit(buf):
        y = tc._decode(tc._unpack(buf, None, 2), book, 2)
        power = y.square().sum(-1)
        trial = (
            torch.where(power > 0, (x.float() * y).sum(-1) / power, init.float())
            .clamp(0, 65504)
            .half()
        )

        def scores(sc):
            out = (y * sc.float()[:, None]).bfloat16().float()
            return (x.float() - out).square().sum(-1), out.square().sum(-1)

        a, p = scores(init)
        b, q = scores(trial)
        return (
            torch.where(b < a, trial, init),
            torch.minimum(a, b),
            torch.where(b < a, q, p),
        )

    # Every word includes the lane boundary between symbols 3 and 4.
    for words in (
        values,
        values[torch.randperm(len(values), device=device, generator=gen)],
    ):
        packed = words.to(torch.int16).view(n, 16)
        ref = fit(packed)
        fn = mod.parity._functions(device)["trellis2_first"]
        result = [torch.empty_like(t) for t in ref]
        mod.front._launch(fn, n // 8, 256, x, book, init, packed, *result)
        for a, b in zip(ref, result, strict=True):
            same(a, b)
