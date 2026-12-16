import importlib

import pytest
import torch


@pytest.fixture
def mod(kernel):
    return importlib.import_module(kernel.__name__ + ".parity")


def legal(x):
    return all(
        (x & k).bit_count() % 2 == 0 for k in (65535, 0xAAAA, 0xCCCC, 0xF0F0, 0xFF00)
    )


def test_all_h16_symbols(mod, same):
    words = [x for x in range(65536) if legal(x)]
    values = mod._book(torch.device("cpu")).int() & 65535
    assert len(words) == 2048 and min(x.bit_count() for x in words if x) == 4
    assert sorted(values.tolist()) == words
    # Exercise all 2048 indices in each of the eight possible positions.
    a = values[:, None].expand(-1, 8).contiguous().roll(8, 0)
    a = torch.stack([a[:, j].roll(j * 311, 0) for j in range(8)], 1)
    signs = (((a[..., None] >> torch.arange(16, dtype=torch.int32)) & 1) != 0).view(
        -1, 128
    )
    tag = (torch.arange(2048) % 256).byte()
    code, t = mod._pack(signs, tag, "h16")
    same((code[:, 2] >> 24).byte(), tag)
    assert t.shape == (0,) and code.nbytes == 12 * len(tag)
    w = mod._unpack(code, "h16")
    recovered = torch.stack((w & 65535, (w >> 16) & 65535), -1).view(-1, 8)
    same(recovered, a)


def test_all_even_nibbles(mod, same):
    alphabet = torch.tensor(
        [x for x in range(16) if x.bit_count() % 2 == 0], dtype=torch.int32
    )
    x = alphabet[
        torch.randint(0, 8, (256, 32), generator=torch.Generator().manual_seed(453))
    ]
    signs = ((x[..., None] >> torch.arange(4, dtype=torch.int32)) & 1).bool()
    tag = torch.arange(256).byte()
    code, t = mod._pack(signs, tag, "e4")
    same(t, tag)
    raw = mod._unpack(code, "e4")
    for j in range(8):
        same((raw >> (4 * j)) & 15, x[:, j::8])
    assert code.nbytes + t.nbytes == 13 * len(tag)


@pytest.mark.parametrize("scheme", ["h16", "e4"])
def test_empty_and_altered_layout(mod, scheme):
    w = mod.ref.trellis.Expert((1, 16, 512), 3, 128, "cpu", cyclic=True)
    c = torch.zeros((1, 16, 4, 3), dtype=torch.int32)
    t = torch.zeros((1, 16, 4) if scheme == "e4" else (0,), dtype=torch.uint8)
    z = mod.Coded(w, c, t, scheme)
    assert z.reference(1).shape == (0, 16, 512)
    with pytest.raises(ValueError):
        mod.Coded(w, c, t, "h16" if scheme == "e4" else "e4")
    for bad in [None, True, 1, "bogus"]:
        with pytest.raises(ValueError):
            mod.Coded(w, c, t, bad)
    z.code = z.code.flatten()
    with pytest.raises(ValueError):
        z.restore()
    with pytest.raises(ValueError):
        mod.match_h16(torch.zeros(12, 16))


def test_warp_vs_all_2048(gb10, mod, same):
    # Integer costs keep every sum exact. Tests the numeric minimum
    # and smallest output word for ties, independent of code ordering.
    rng = torch.Generator().manual_seed(211)
    xs = torch.randint(-4, 5, (256, 16), generator=rng).float()
    xs[:32].zero_()
    for i in range(16):
        xs[i, i] = -1
    legal_words = torch.tensor([w for w in range(65536) if legal(w)], dtype=torch.int32)
    mask = ((legal_words[:, None] >> torch.arange(16)) & 1).bool()
    scores = torch.zeros((len(xs), len(mask)))
    for j in range(16):
        val = xs[:, j, None]
        scores += torch.where(mask[None, :, j] != (val < 0), val.abs(), 0.0)
    got = mod.match_h16(xs.cuda())
    same(got.cpu(), legal_words[scores.argmin(1)].short())
    for bad in (xs.cuda()[:3], xs.cuda().half(), xs.cuda()[:, ::2], xs.cuda()[::2]):
        with pytest.raises(ValueError):
            mod.match_h16(bad)


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize("scheme", ["h16", "e4"])
def test_gpu_format(gb10, mod, bits, k, scheme, same):
    w = torch.randn(3, 16, k, device="cuda", dtype=torch.bfloat16)
    p = torch.rand(3, k, device="cuda")
    p[:, 3] = 0
    base = gb10.trellis.pack(
        w, bits, 128, p, signed_scales=True, cyclic=True, closed_search=True
    )
    z = mod.encode(w, base, p, scheme=scheme, adjust=False)
    improved = mod.encode(w, base, p, scheme=scheme, adjust=True)

    def cost(t):
        return ((w.float() - t.float()) * p[:, None]).square().view(-1, 128).sum(-1)

    x = base.reference()
    y = z.reference()
    v = improved.reference()
    same(z.restore(), y)
    same(improved.restore(), v)
    alt = importlib.import_module(gb10.__name__ + ".refine_matrix")
    same(alt.restore(z), y)
    for rows, width in ((4, 64), (16, 256)):
        same(alt.restore(improved, rows=rows, width=width), v)
    size = 12 if scheme == "h16" else 13
    assert z.nbytes == improved.nbytes == base.nbytes + size * w.numel() // 128
    assert (cost(v) <= cost(y)).all() and (cost(y) < cost(x)).any()
    mode, gain = improved.components()
    assert torch.equal(gain.flatten() > 0, cost(v) < cost(x))
    assert mode.max() <= 15
    # Every tag is legal, including a zero gain with a nonzero mode ID.
    ids = (
        torch.arange(base.scale.numel(), device="cuda").int().view_as(base.scale) % 256
    )
    z.code.random_(-(1 << 31), 1 << 31)
    if scheme == "h16":
        z.code[..., 2] = (z.code[..., 2] & 0xFFFFFF) | (ids << 24)
    else:
        z.tag.copy_(ids)
    gold = z.reference()
    same(z.restore(), gold)
    same(alt.restore(z), gold)
    trial = mod.encode(x, base, p, scheme=scheme, modes=1)
    same(trial.restore(), x)


def test_scheme_arguments(mod):
    b = mod.ref.trellis.Expert((1, 16, 512), 2, 128, "cpu", cyclic=True)
    b.scale.zero_()
    b.column.fill_(1)
    x = torch.zeros(1, 16, 512, dtype=torch.bfloat16)
    p = torch.ones(1, 512)
    for options in (
        {"modes": 0},
        {"modes": False},
        {"modes": 17},
        {"adjust": 1},
        {"scheme": "a"},
    ):
        with pytest.raises(ValueError):
            mod.encode(x, b, p, **options)
    with pytest.raises(ValueError):
        mod.encode(x, b, p.fill_(float("nan")))
