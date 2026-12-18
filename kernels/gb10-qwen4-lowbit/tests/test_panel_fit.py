"""Guard every scale, energy and error bit before ranking signed panels."""

from importlib import import_module

import pytest
import torch


def test_scope(kernel):
    with pytest.raises(TypeError):
        kernel.rust_panel_fit(1).__enter__()
    mod = import_module(kernel.__name__ + ".panel_fit")
    assert mod._CALLS.get() is None
    with pytest.raises(LookupError), kernel.rust_panel_fit() as counts:
        assert counts is mod._CALLS.get()
        with kernel.rust_panel_fit(False):
            assert mod._CALLS.get() is None
        assert counts is mod._CALLS.get()
        raise LookupError
    assert mod._CALLS.get() is None


def reference(t, x, col, prior, book, bits, codes, cyclic):
    lo, hi, scale = codes
    q = t._unpack(lo, hi, bits)
    y = t._rows(t._decode(q, book, bits, cyclic=cyclic))
    target = (x.float() * prior).reshape(-1, 128)
    m = ((y.reshape_as(x) * col) * prior).reshape(-1, 128)
    a = (target * m).sum(-1)
    b = m.square().sum(-1)
    fit = torch.where(b > 0, a / b, scale.float()).clamp(0, 65504).half()

    def step(scale):
        stored = ((y * scale.float()[:, None]).reshape_as(x) * col).bfloat16().float()
        z = (stored * prior).view_as(target)
        return (target - z).square().sum(-1), z.square().sum(-1)

    old, power = step(scale)
    new, alt = step(fit)
    change = new < old
    return (
        torch.where(change, fit, scale),
        torch.minimum(new, old),
        torch.where(change, alt, power),
    )


def operands(t, bits, shape):
    dev = torch.device("cuda", torch.cuda.current_device())
    n, _, k = shape
    x = (torch.randn(shape, device=dev) * 0.022).bfloat16()
    col = torch.rand((n, 1, k), device=dev).clamp_min(2**-14)
    prior = torch.randn_like(col)
    count = x.numel() // 128
    lo = torch.randint(-32768, 32768, (count * 4, 4), device=dev, dtype=torch.int16)
    hi = torch.randint(
        0, 256, lo.shape if bits == 3 else (0,), device=dev, dtype=torch.uint8
    )
    scale = torch.rand(count, device=dev).half()
    book = t._book(bits, dev)
    if count >= 16:
        z = x.view(-1, 128)
        for j, value in enumerate((0.0, -0.0, 1.5, -64.0, 64.0, 2**-133, -(2**-126))):
            z[j].fill_(value)
        col[0, 0, :8] = 2**-14
        prior[0, 0, 8:16] = -0.0
        scale[:8] = scale.new_tensor([0.0, -0.0, 65504.0, 2**-24, 1.0, 1.0, 2.0, 4.0])
    if count >= 1024:
        mag = torch.arange(0x4281, device=dev, dtype=torch.int32)
        patterns = torch.cat((mag, mag | 0x8000)).to(torch.int16)
        z = x.view(torch.int16).flatten()
        z[4096 : 4096 + len(patterns)] = patterns
        prior[-1, 0, :128] = 65536.0
        col[-1, 0, :16] = 2**14
    return x, col, prior, book, (lo, hi, scale)


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("cyclic", [False, True])
def test_panel_rounding(gb10, same, bits, cyclic):
    t = gb10.trellis
    shapes = [
        (1, 1, 128),
        (2, 3, 128),
        (3, 5, 256),
        (8, 1, 512),
        (2, 33, 2048),
        (1, 512, 2048),
    ]
    for shape in shapes:
        x, col, prior, book, codes = operands(t, bits, shape)
        want = reference(t, x, col, prior, book, bits, codes, cyclic)
        signed = (*codes[:2], -codes[2])
        expected = t._panel_error(x, col, prior, 128, book, bits, signed, cyclic=cyclic)
        with gb10.rust_panel_fit() as calls:
            actual = t.panel_fit._run(
                x, col, prior, 128, book, bits, codes, cyclic, rank=False
            )
            rank = t._panel_error(x, col, prior, 128, book, bits, signed, cyclic=cyclic)
            for a, b in zip(want, actual, strict=True):
                same(a, b)
            same(expected, rank)
            assert calls == {f"panel_fit{bits}": 1, f"panel_rank{bits}": 1}


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize(
    "cyclic,signed,group",
    [(False, False, 128), (False, True, 128), (True, True, 128), (False, True, 64)],
)
def test_packed(gb10, same, bits, cyclic, signed, group):
    t = gb10.trellis
    dev = torch.device("cuda", torch.cuda.current_device())
    x = (torch.randn(9, 16, 512, device=dev) * 0.02).bfloat16()
    p = torch.rand(9, 512, device=dev)
    x[1].fill_(-0.0)
    x[2].zero_()
    p[4].zero_()
    x[7].mul_(1e-24)
    x[8].fill_(64)

    def pack():
        return t.pack(
            x, bits, group, p, signed_scales=signed, cyclic=cyclic, closed_search=cyclic
        )

    a = pack()
    for search in (False, True):
        with gb10.rust_panel_fit() as counts, gb10.rust_viterbi(search):
            b = pack()
        expected = {f"panel_fit{bits}": 16 if signed else 4}
        if signed:
            expected[f"panel_rank{bits}"] = 8
        assert counts == (expected if group == 128 else {})
        assert a.state_dict().keys() == b.state_dict().keys()
        for k, orig in a.state_dict().items():
            same(orig, b.state_dict()[k])
        same(a.reference(), b.reference())


def test_invalid(gb10):
    t = gb10.trellis
    x, col, p, book, words = operands(t, 3, (3, 5, 128))
    lo, hi, s = words
    with gb10.rust_panel_fit() as counts:
        args = [x, col, p, 128, book, 3, words, True]
        for at, bad in [
            (0, x[:, ::2]),
            (1, col.squeeze(1)),
            (2, p.double()),
            (4, book[1:]),
            (5, 4),
            (6, (lo, hi[:-1], s)),
            (6, (lo[:-1], hi, s)),
            (6, (lo, hi, s[:-1])),
            (7, 1),
        ]:
            sample = list(args)
            sample[at] = bad
            with pytest.raises(ValueError, match="group-128"):
                t.panel_fit._run(*sample, rank=True)
        assert not counts
