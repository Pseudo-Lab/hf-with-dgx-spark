"""Independent sign algebra and exact paired BF16 decode for the residual bit."""

import importlib
import random
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def api(kernel):
    return importlib.import_module(kernel.__name__ + ".refine")


def make(api, bits=2, k=512, device="cpu", m=16):
    n = 3
    w = api.trellis.Expert((n, m, k), bits, 128, device, cyclic=True)
    rng = torch.Generator(device=device).manual_seed(0x1352026)
    for arr in (w.low, w.high):
        arr.random_(-32768, 32768, generator=rng)
    w.column.uniform_(0.1, 3.25, generator=rng)
    w.scale.uniform_(-1, 1, generator=rng)
    w.scale[0, 0, 0] = -0.0
    w.column[1, 0] = 2**-14
    code = torch.empty((n, m, k // 32), dtype=torch.int32, device=device)
    code.random_(-(1 << 31), 1 << 31, generator=rng)
    tag = torch.empty_like(w.scale, dtype=torch.int16)
    tag.random_(-32768, 32768, generator=rng)
    tag &= -0x4001
    # Include every basis in both rows, with varied wraparound histories.
    tag.flatten()[:16] = torch.tensor(
        [0x3400 + (i & 7) - (32768 if i > 7 else 0) for i in range(16)], device=device
    )
    tag[0, 0, 0] = 0
    code[0, 0, :4] = torch.tensor([0, -1, 1, -(1 << 31)], device=device)
    return api.Refined(w, code, tag)


def test_butterflies_all_modes(api):
    rng = random.Random(0x1352026)
    assert api.MASKS == (0,) + tuple(rng.getrandbits(32) for i in range(15))
    for column in range(32):
        words = torch.full((16, 4), 1 << column, dtype=torch.int64).int()
        mode = torch.arange(16)
        got = api._inverse(words, mode)
        expected = []
        for i, mask in enumerate(api.MASKS):
            row = []
            for j in range(32):
                value = 1 - 2 * (column == j)
                if i:
                    value = (32 if j == 0 else 0) - 2 * (
                        1 - 2 * ((column & j).bit_count() % 2)
                    )
                    if mask & (1 << j):
                        value = -value
                row.append(value)
            expected.append(row)
        assert torch.equal(
            got, torch.tensor(expected).float()[:, None, :].expand_as(got)
        )


def test_metadata_encodes_all_16_modes(api, same):
    # Half of the smallest normal, a tie on a retained bit, saturation.
    a = torch.tensor([-1.0, 0.0, 2**-15, 0.5, 1.0 + 2**-8, 8192.0, 12000.0])
    for i in range(16):
        tag, gain = api._metadata(a, i)
        mode, decoded = api.components(tag)
        assert mode.tolist() == [i] * len(a)
        same(gain, decoded)
        assert decoded.tolist() == [0.0, 0.0, 2**-15, 0.5, 1 + 2**-7, 8192, 8192]


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("k", [512, 2048])
def test_strict_panel_fit(api, bits, k, same):
    raw = make(api, bits, k)
    base = raw.base
    x = base.reference()
    p = torch.linspace(0.25, 1.25, k).repeat(3, 1)
    identical = api.refine(x, base, p)
    assert identical.nbytes == base.nbytes + x.numel() // 8 + x.numel() // 64
    assert not identical.tag.any() and not identical.code.any()
    same(identical.reference(), x)
    torch.manual_seed(741)
    w = (x.float() + torch.randn_like(x, dtype=torch.float32) * 0.2).bfloat16()
    # One spike per 32 positions is exactly a Walsh column sum.
    # Random columns alone can legitimately prefer the identity in
    # every panel, especially with highly uneven column scales.
    w[0, 1, :128] = x[0, 1, :128]
    w[0, 1, :128:32] += base.column[0, :128:32].bfloat16() * 4
    direct = api.refine(w, base, p, modes=1)
    fit = api.refine(w, base, p)

    def err(value):
        return ((w.float() - value.float()) * p[:, None]).square().view(-1, 128).sum(-1)

    a, b, c = map(err, (x, direct.reference(), fit.reference()))
    assert (c <= b).all() and (b <= a).all() and (c < b).any()
    mode, gain = api.components(fit.tag)
    assert ((gain.flatten() > 0) == (c < a)).all()
    assert int(mode[0, 1, 0]) > 0
    same(fit.reference(1, -1), fit.reference()[1:-1])
    assert fit.reference(1, 0).shape == (0, 16, k)


def trimmed(api, source):
    b = source.base
    n, m, k = b.shape
    c = source.code.view(n, m, k // 128, 4) & 0xFFFFFF
    tag = (
        (torch.arange(b.scale.numel(), device=b.low.device) % 256)
        .byte()
        .view_as(b.scale)
    )
    return api.Refined(b, api._pack24(c).flatten(-2), tag, trim=True)


def test_trim_all_indices(api, same):
    rng = torch.Generator().manual_seed(543)
    c = torch.randint(0, 1 << 24, (1024, 4), dtype=torch.int32, generator=rng)
    c[0] = torch.tensor([0, 1, (1 << 24) - 1, 0xFFAABC])
    packed = api._pack24(c)
    assert packed.numel() * 4 == c.numel() * 3
    same(c, api._unpack24(packed))
    same(
        packed[0],
        torch.tensor([0xBC000000, 0xAA000001, 0xFFFFFFFF], dtype=torch.int64).int(),
    )
    z = trimmed(api, make(api, 3, k=2048))
    mode, gain = z.components()
    assert torch.equal(mode.flatten(), torch.arange(mode.numel()) % 16)
    assert torch.equal(
        gain,
        z.base.scale.float().abs()
        * (z.tag // 16)
        * torch.where(mode == 0, 1 / 64, 1 / 512),
    )
    z.tag.zero_()
    same(z.reference(), z.base.reference())
    z.trim = False
    with pytest.raises(ValueError):
        z.reference()


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize("trim", [False, True])
def test_flip_fit_keeps_only_improvements(api, bits, k, trim):
    b = make(api, bits, k).base
    torch.manual_seed(42)
    p = torch.rand(3, k)
    x = (b.reference().float() + torch.randn(b.shape) * 0.4).bfloat16()
    first = api.refine(x, b, p, trim=trim)
    improved = api.refine(x, b, p, trim=trim, adjust=True)

    def err(z):
        return (
            ((x.float() - z.reference().float()) * p[:, None])
            .square()
            .view(-1, 128)
            .sum(-1)
        )

    lo = err(improved)
    assert (lo <= err(first)).all() and (lo <= err(b)).all()
    assert improved.nbytes == b.nbytes + x.numel() // 128 * (13 if trim else 18)
    if trim:
        assert improved.code.shape == (3, 16, k // 128 * 3)
        assert improved.tag.dtype == torch.uint8


def test_disallow_unknown_layout(api):
    z = make(api)
    p = torch.ones(3, 512)
    x = z.base.reference()
    with pytest.raises(RuntimeError, match="GB10"):
        z.restore()
    with pytest.raises(ValueError):
        api.Refined(SimpleNamespace(), z.code, z.tag)
    for bad in (0, 17, True, 3.5):
        with pytest.raises(ValueError):
            api.refine(x, z.base, p, modes=bad)
    with pytest.raises(ValueError):
        api.refine(x, z.base, p, weighted=1)
    for value in (float("inf"), float("nan"), 65537):
        with pytest.raises(ValueError):
            api.refine(x, z.base, p.fill_(value))
    z.base.cyclic = False
    with pytest.raises(ValueError):
        z.reference()
    z.base.cyclic = True
    z.base.fragment_words = True
    with pytest.raises(ValueError):
        z.reference()


@pytest.mark.parametrize(
    "attr", ["low", "high", "scale", "column", "bias", "code", "tag"]
)
def test_disallow_changed_buffers(api, attr):
    z = make(api, 3)
    obj = z if attr in ("code", "tag") else z.base
    arr = getattr(obj, attr)
    for bad in (
        arr.float(),
        arr.flatten(),
        arr._neg_view(),
        torch.empty((*arr.shape, 2), dtype=arr.dtype)[..., 0],
    ):
        setattr(obj, attr, bad)
        with pytest.raises(ValueError):
            z.restore()
    if attr in ("bias", "column"):
        setattr(
            obj, attr, torch.empty(arr.numel() + 1, dtype=arr.dtype)[1:].view_as(arr)
        )
        with pytest.raises(ValueError):
            z.restore()


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize("m", [16, 48])
@pytest.mark.parametrize("trim", [False, True])
def test_cuda_residual(gb10, api, bits, k, m, same, trim):
    z = make(api, bits, k, "cuda", m)
    if trim:
        z = trimmed(api, z)
    expected = z.reference()
    same(z.restore(), expected)
    alt = importlib.import_module(gb10.__name__ + ".refine_matrix")
    for width in (64, 128, 256):
        same(alt.restore(z, width=width), expected)
    # Include both -0 and +0. Disabling all corrections must preserve
    # the bits of the base, even for a negative scale.
    z.tag.zero_()
    same(z.restore(), z.base.reference())
    w = torch.randn(z.base.shape, dtype=torch.bfloat16, device="cuda")
    p = torch.rand(3, k, device="cuda")
    b = api.trellis.pack(
        w, bits, 128, p, signed_scales=True, cyclic=True, closed_search=True
    )
    for weighted in (False, True):
        fit = api.refine(w, b, p, weighted=weighted, trim=trim, adjust=True)
        out = fit.restore()
        same(out, fit.reference())
        same(alt.restore(fit), out)

        def err(value):
            return (
                ((w.float() - value.float()) * p[:, None])
                .square()
                .view(-1, 128)
                .sum(-1)
            )

        assert (err(out) <= err(b.reference())).all()
