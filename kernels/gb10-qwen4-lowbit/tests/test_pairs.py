"""Ordered projection and partial-vector checks for CUDA Rust."""

import importlib

import pytest
import torch


def pair_module(kernel):
    return importlib.import_module(kernel.__name__ + ".pairs")


def test_kernel_schedule(kernel):
    pairs = pair_module(kernel)
    assert len(pairs.NAMES) == len(set(pairs.NAMES)) == 38
    for bits in (4, 8, 12):
        for k in (2048, 4096):
            for n in range(18):
                first = 4 if (k == 4096 and bits != 4) else 6
                d = pairs.shape(bits, k, n)
                if not first <= n <= 16:
                    assert d is None
                else:
                    assert n <= d <= 16
                    assert f"project{bits}_k{k}_d{d}" in pairs.NAMES


def test_groups(kernel):
    pairs = pair_module(kernel)
    keys = set()
    for tiles in (1, 2, 4):
        for m in (16, 32, 48, 2048, 2560):
            for k, widths in pairs.WIDTHS.items():
                for d in widths:
                    if d < 6:
                        continue
                    key, blocks, threads, grid_y = pairs._plan(4, tiles, m, k, d)
                    assert grid_y == tiles and key in pairs.NAMES
                    assert 32 <= threads <= 256 and threads % 32 == 0
                    grouped = "x" in key
                    rows = int(key[-1]) if grouped else 1
                    assert blocks * rows * threads == m * 16
                    if d == 6:
                        assert grouped == (k == 2048 and tiles == 4)
                    keys.add(key)
                    base = pairs._plan(4, tiles, m, k, d, grouped=False)
                    assert base == (f"project4_k{k}_d{d}", m // 8, 128, tiles)
                    keys.add(base[0])
    assert keys == {name for name in pairs.NAMES if name.startswith("project4")}


@pytest.mark.parametrize("bits", [12, 8, 4])
@pytest.mark.parametrize("shape", [(8192, 2048), (2048, 4096), (2 * 2560, 2048)])
def test_pairs(gb10, bits, shape, same):
    pairs = pair_module(gb10)
    m, k = shape
    tiles = 2 if m == 5120 else m // 2048
    data = torch.randn((tiles, m // tiles, k), device="cuda", dtype=torch.bfloat16)
    data[0, 0].zero_()
    data[0, 1, ::128] *= 2**-22
    data[0, 2, -1] = 2**23 if bits == 12 else 12
    if bits == 12:
        w = gb10.lossless.encode(data)
    elif bits == 8:
        w = gb10.dense.symmetric.pack(data)
    else:
        w = gb10.pack(data, 4, group=32, starts=1, steps=2)
    ref = w.reference().view(m, k)
    gb10.lanes.transform(w)
    binding = gb10.front.qualify(data.device)
    assert binding is not None
    x = torch.randn((16, 1, k), device=data.device, dtype=data.dtype)
    x[4] = -0.0
    x[7, :, ::2] *= 2**22
    x[15] = 0
    expected = torch.cat([torch.nn.functional.linear(t, ref) for t in x.split(1)])
    for n in range(1, 17):
        y = pairs.project(binding, x[:n], w)
        same(y, expected[:n])
        if bits == 4 and n >= 6:
            d = pairs.shape(bits, k, n)
            same(pairs._project(binding, x[:n], w, d, grouped=False), expected[:n])
        if n > 8:
            same(pairs.project(None, x[:n], w), expected[:n])
    for bad in (x[::2], x.float(), x.cpu(), x.view(16, 2, -1), x[:0]):
        with pytest.raises(ValueError):
            pairs._project(binding, bad, w, 16)


@pytest.mark.parametrize("tiles, rows", [(1, 16), (2, 32), (3, 2560)])
def test_full_vocabulary(gb10, same, tiles, rows):
    pairs = pair_module(gb10)
    data = torch.randn(tiles, rows, 2048, device="cuda", dtype=torch.bfloat16)
    data[0, 0].zero_()
    data[0, 1, ::16] *= 2**-16
    data[0, 2, -1] = 12
    w = gb10.pack(data, 4, group=32, starts=1, steps=2)
    ref = w.reference().view(-1, 2048)
    x = torch.randn(32, 2048, dtype=data.dtype, device=data.device)
    x[16].zero_()
    x[17].fill_(-0.0)
    x[31, ::4] *= 2**23
    expected = torch.cat([torch.nn.functional.linear(t, ref) for t in x.split(1)])
    binding = gb10.front.qualify(x.device)
    assert binding is not None
    with pytest.raises(ValueError):
        pairs._vocab32(binding, x, w)
    gb10.lanes.transform(w)
    baseline = torch.cat([pairs.project(binding, t, w) for t in x.split(16)])
    same(expected, baseline)
    for z in (x, x[:, None]):
        same(pairs._vocab32(binding, z, w), expected.view(*z.shape[:-1], -1))
    for bad in (
        x[:31],
        x.float(),
        x.cpu(),
        x.view(16, 2, 2048),
        x.T.contiguous().T,
        torch._neg_view(x),
    ):
        with pytest.raises(ValueError):
            pairs._vocab32(binding, bad, w)
    for name in ("low", "scale", "bias", "column"):
        value = getattr(w, name)
        setattr(w, name, value.flatten()[:-1])
        with pytest.raises(ValueError):
            pairs._vocab32(binding, x, w)
        setattr(w, name, value)


def full_head_reference(x, data):
    """Compare at the actual 248,320-row GEMV size, even for small tile tests.

    The pinned backend can change its reduction when passed a small weight
    matrix. Place the real test rows in three widely separated regions.
    """
    raw = data.view(-1, 2048)
    n = len(raw)
    weights = torch.zeros(248320, 2048, device=x.device, dtype=x.dtype)
    anchors = (0, 40 * 2560 + 16, 248320 - n)
    for start in anchors:
        weights[start : start + n].copy_(raw)
    y = torch.cat([torch.nn.functional.linear(p, weights) for p in x.split(1)])
    ref = y[:, :n].contiguous()
    for start in anchors[1:]:
        assert torch.equal(
            ref.view(torch.int16), y[:, start : start + n].view(torch.int16)
        )
    return ref


@pytest.mark.parametrize(
    "tiles, rows, mode", [(1, 16, "uniform"), (2, 48, "outliers"), (3, 2560, "mixed")]
)
def test_verbatim_vocabulary(gb10, same, tiles, rows, mode):
    pairs = pair_module(gb10)
    data = torch.randn(tiles, rows, 2048, dtype=torch.bfloat16, device="cuda")
    if mode == "uniform":
        data.copy_(data.sign().add_(0.25))
    elif mode == "outliers":
        data[..., ::128] = 2**21
        data[..., 1::128] = -(2**-19)
    else:
        data[0, 0].fill_(-0.0)
        data[0, 1, ::16] = 2**-23
        data[0, -1, -1] = 2**26
    x = torch.randn(32, 2048, dtype=data.dtype, device=data.device)
    x[0].zero_()
    x[16].fill_(-0.0)
    x[31, ::3] *= 2**16
    w = gb10.lossless.encode(data)
    if mode == "uniform":
        assert w.literals.numel() == 0
    elif mode == "outliers":
        assert w.literals.numel() == w.low.numel()
    binding = gb10.front.qualify(x.device)
    assert binding is not None
    with pytest.raises(ValueError):
        pairs._vocab12(binding, x, w)
    gb10.lanes.transform(w)
    same(data, w.reference())
    ref = full_head_reference(x, data)
    baseline = torch.cat([pairs.project(binding, p, w) for p in x.split(16)])
    same(ref, torch.cat([pairs.project(None, p, w) for p in x.split(16)]))
    same(ref, baseline)
    same(ref, pairs._vocab12(binding, x, w))
    same(ref[:, None], pairs._vocab12(binding, x[:, None], w))
    for bad in (x[:31], x.float(), x.cpu(), x.T.contiguous().T, torch._neg_view(x)):
        with pytest.raises(ValueError):
            pairs._vocab12(binding, bad, w)
    for name in ("low", "high", "literals", "tags"):
        buf = getattr(w, name)
        if buf.numel():
            setattr(w, name, buf[1:])
            with pytest.raises(ValueError):
                pairs._vocab12(binding, x, w)
            setattr(w, name, buf)
    for tag in (-1 - w.literals.numel() // 128, 128):
        w.tags[-1] = tag
        with pytest.raises(ValueError, match="offset"):
            pairs._vocab12(binding, x, w)


def test_linked_lossless_head(kernel):
    front = kernel.front
    assert not front._LINKED_VOCAB128.get()
    with pytest.raises(TypeError), front.linked_vocab128(128):
        pytest.fail("Accepted a non-boolean grid")
    with front.linked_vocab128():
        assert front._LINKED_VOCAB.get() and front._LINKED_VOCAB128.get()
        with front.linked_vocab128(False):
            assert not front._LINKED_VOCAB128.get() and front._LINKED_VOCAB.get()
        assert front._LINKED_VOCAB128.get()
    assert not front._LINKED_VOCAB.get() and not front._LINKED_VOCAB128.get()


@pytest.mark.parametrize("mode", ["uniform", "outliers", "mixed"])
def test_verbatim_interleaved(gb10, mode):
    pairs = pair_module(gb10)
    raw = torch.randn(2, 2560, 2048, dtype=torch.bfloat16, device="cuda")
    if mode == "uniform":
        raw.copy_(raw.sign().add_(0.25))
    else:
        y = raw if mode == "outliers" else raw[:, ::17, :]
        y[..., ::128] = 2**22
        y[..., 1::128] = -(2**-27)
    x = torch.randn(128, 2048, dtype=raw.dtype, device=raw.device)
    x[::32].zero_()
    x[31::32].fill_(-0.0)
    x[45] *= 2.0**-123
    x[96] *= 2.0**48
    w = gb10.lossless.encode(raw)
    binding = gb10.front.qualify(x.device)
    assert binding is not None
    gb10.lanes.transform(w)
    if mode == "outliers":
        assert w.literals.numel() == raw.numel()
    gold = torch.cat(
        [torch.nn.functional.linear(row, raw.view(-1, 2048)) for row in x.split(1)]
    )

    def run():
        return pairs._vocab12(binding, x, w, interleaved=True)

    assert torch.equal(gold.view(torch.int16), run().view(torch.int16))
    assert torch.equal(
        gold.view(torch.int16),
        pairs._vocab12(binding, x[:, None], w, interleaved=True)
        .squeeze(1)
        .view(torch.int16),
    )
    for bad in (x[:96], x[:32], x.float()):
        with pytest.raises(ValueError):
            pairs._vocab12(binding, bad, w, interleaved=True)
    with pytest.raises(ValueError):
        pairs._vocab12(binding, x, w)
    with pytest.raises(ValueError):
        pairs._vocab12(binding, x, w, interleaved=1)
    prev = w.tags[0].clone()
    w.tags[0] = -(w.literals.numel() // 128) - 1
    try:
        with pytest.raises(ValueError, match="offset"):
            run()
    finally:
        w.tags[0].copy_(prev)


@torch.inference_mode()
def test_affine_interleaved(gb10):
    """Exercise every 512-channel boundary and distinct tiles on a live graph."""
    pairs = pair_module(gb10)
    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(741)
    x = torch.randn(128, 1, 2048, device=device, dtype=torch.bfloat16, generator=rng)
    x[::32].zero_()
    x[31::32].fill_(-0.0)
    x[45] *= 2.0**-123
    x[96] *= 2.0**43
    data = torch.randn(2, 2560, 2048, device=device, dtype=x.dtype, generator=rng)
    data[:, ::507].zero_()
    data[1, 1::16, ::128] *= 2**-16
    w = gb10.pack(data, 4, group=32, starts=1, steps=2)
    dense = w.reference().view(-1, 2048)
    binding = gb10.front.qualify(device)
    assert binding is not None

    def run(v):
        return pairs._vocab4_groups(binding, v, w, interleaved=True)

    with pytest.raises(ValueError):
        run(x)
    gb10.lanes.transform(w)
    want = full_head_reference(x[:, 0], dense)
    with gb10.front.observe() as seen:
        got = run(x)
    assert seen == ["vocab4_d128"]
    assert torch.equal(got[:, 0].view(torch.int16), want.view(torch.int16))
    assert torch.equal(run(x[:, 0]).view(torch.int16), want.view(torch.int16))
    for bad in (
        x[:96],
        x[1:],
        x.float(),
        x.cpu(),
        torch._neg_view(x),
        x.transpose(0, 2).contiguous().transpose(0, 2),
    ):
        with pytest.raises(ValueError):
            run(bad)
    with pytest.raises(ValueError):
        pairs._vocab4_groups(binding, x, w, interleaved=1)
    for key in ("low", "scale", "bias", "column"):
        value = getattr(w, key)
        setattr(w, key, value[..., 1:])
        with pytest.raises(ValueError):
            run(x)
        setattr(w, key, value)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            out = run(x)
        for i in range(3):
            if i == 1:
                x[1::5].neg_()
            if i == 2:
                x[::3].zero_()
            ref = pairs._vocab4_groups(binding, x, w)
            out.fill_(torch.nan)
            g.replay()
            assert torch.isfinite(out).all() and torch.equal(
                out.view(torch.int16), ref.view(torch.int16)
            )
    torch.cuda.current_stream().wait_stream(stream)


def test_reject_short_affine_tile(gb10):
    pairs = pair_module(gb10)
    x = torch.zeros(128, 2048, device="cuda", dtype=torch.bfloat16)
    w = gb10.pack(x[:16].unsqueeze(0), 4, group=32, starts=1, steps=2)
    gb10.lanes.transform(w)
    with pytest.raises(ValueError):
        pairs._vocab4_groups(gb10.front.qualify(x.device), x, w, interleaved=True)
