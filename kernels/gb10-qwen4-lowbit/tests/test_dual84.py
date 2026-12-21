"""Two signed banks of four and 42 tag pairs in a 672-byte dictionary."""

from dataclasses import replace
from importlib import import_module

import pytest
import torch
from test_radix84 import levels, samples
from test_stripe84 import dense


def banks(dev):
    grid = ((torch.arange(42 * 8).view(42, 8) - 120) / 512).bfloat16()
    grid[1, :4] = torch.tensor([2, 0, 1, 3], dtype=torch.int16).view(torch.bfloat16)
    grid[1, 0] = -torch.tensor(2, dtype=torch.int16).view(torch.bfloat16)
    grid[2, :4] = torch.tensor([-0.5, -0.0, 0.0, 0.25])
    return grid.to(dev)


def unpack(raw, tags, grid):
    # Recover selectors in canonical order before unswizzling the four
    # groups within K32. Do not consult the packed words or sign table.
    n, m, p = raw.shape
    at = torch.arange(8, device=raw.device)
    index = (raw[..., None] >> (4 * at)) & 3
    pair = tags[..., None] // 2
    values = grid[pair, index + 4 * (at // 4)]
    sign = tags[..., None] & 1
    for bit in (1, 2, 4):
        sign = sign ^ ((pair & at & bit) != 0)
    data = torch.where(sign.bool(), -values, values)
    return data.reshape(-1, 4, 4, 2).transpose(1, 2).reshape(n, m, 8 * p)


def scaled(w, codes):
    factors = (codes.to(torch.int16) + 0x3F00).view(torch.bfloat16)
    return (
        w.float() * factors.repeat_interleave(128, 1).unsqueeze(-1).float()
    ).bfloat16()


@pytest.mark.parametrize("quint", [False, True], ids=["dual84", "quint84"])
def test_dual_routes(gb10, same, quint):
    family = "quint84" if quint else "dual84"
    api = import_module(gb10.__name__ + ".lane_tables")
    nested = import_module(gb10.__name__ + ".nested")
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(dev)
    enc = api.Encoder(levels().to(dev), walsh=True, sign128=True)
    ids = torch.arange(8, device=dev).repeat(3, 1)
    ids[1] = ids[0].flip(0)
    ids[2].fill_(7)
    ops = []
    gold = []
    bases = []
    for m, k in ((1024, 2048), (2048, 512)):
        raw, tags = (t.to(dev) for t in samples(8, m, k))
        grid = banks(dev)
        base = enc.pack(raw, radix84=True)
        codes = (37 * torch.arange(8 * m // 128, device=dev)).byte().view(8, -1)
        codes[0, :4] = torch.tensor([0, 127, 128, 129], device=dev, dtype=torch.uint8)
        codes[-1, -1] = 255
        old = api.dual_stripes(base, codes, grid)
        op = api.quintets(raw, codes, grid) if quint else old
        assert op.quint is quint and op.low.nbytes == base.low.nbytes
        assert (op.low.data_ptr() == base.low.data_ptr()) is (not quint)
        assert torch.equal(old.table, op.table)
        assert op.table.nbytes == 672 + codes.numel()
        view = nested.Expert(op, grouped=True).view()
        assert view.quint is quint and view.dual and view.striped and view.radix84
        gold.append(scaled(unpack(raw, tags, grid), codes))
        for bad in (
            grid[:-1],
            grid.t(),
            grid.float(),
            grid.cpu(),
            grid.flatten(),
            grid.flip(-1),
            grid + 10,
            grid * float("nan"),
            None,
        ):
            with pytest.raises(ValueError):
                api.dual_stripes(base, codes, bad)
        grid.fill_(1)
        codes.zero_()
        for bad in (codes[:-1], codes.float(), codes.flatten(), None):
            with pytest.raises(ValueError):
                api.dual_stripes(base, bad, grid)
        with pytest.raises(ValueError):
            api.dual_stripes(op, codes, grid)
        unaligned = torch.empty(op.table.numel() + 2, device=dev, dtype=torch.int32)[2:]
        for bad in (
            replace(op, table=unaligned),
            replace(op, table=op.table[:-1]),
            replace(op, striped=False),
            replace(op, radix84=False),
            replace(op, striped=1),
            replace(op, dual=1),
            replace(op, dual=False),
            replace(op, quint=1),
            replace(op, quint=not quint),
        ):
            with pytest.raises(ValueError):
                bad.validate()
        with pytest.raises(ValueError):
            nested.Expert(op, stream=True)
        bases.append(old if quint else api.scale_stripes(base, codes))
        ops.append(view)
    x = torch.randn(3, 2048, dtype=torch.bfloat16, device=dev)
    x[0, ::257] = -0.0
    ys = torch.randn(24, 512, dtype=x.dtype, device=dev)
    panel, packed = api._panel(binding, x, ids, *ops)
    for i, data in enumerate((x, ys)):
        op = ops[i]
        side = ("up", "down")[i]
        want = dense(data, ids, gold[i])
        single = data[: 1 if i == 0 else 8]
        vectors = data.reshape(-1, 4, 4, 2).transpose(1, 2).contiguous().view_as(data)
        with api.front.observe() as hits:
            same(op.project(data, ids), want)
            with api.single_route_tables():
                same(op.project(single, ids[:1]), want[:8])
            same(panel(packed if i == 0 else vectors, i == 0), want)
        assert hits == [
            family + suffix + "_" + side for suffix in ("", "_token", "_vector")
        ]
        bad = ids[:1].clone()
        bad[0] = torch.tensor(
            [-1, 8, 256, -(2**63), 2**32, 9, 2**60, 2**31], device=dev
        )
        with api.single_route_tables():
            assert not op.project(single, bad).view(torch.int16).any()
            for name in ("digits", "mul", "pair16", "pair8", "pair16d", "pair8d"):
                with api.quint_digits(name), api.front.observe() as decoded:
                    same(op.project(single, ids[:1]), want[:8])
                    assert not op.project(single, bad).view(torch.int16).any()
                    with api.quint_digits("token"):
                        same(op.project(single, ids[:1]), want[:8])
                    same(op.project(data, ids), want)
                first = "_" + name if quint else "_token"
                assert decoded == [
                    family + suffix + "_" + side
                    for suffix in (first, first, "_token", "")
                ]
            assert api._DIGITS.get() == "token"
            with api.warp_signs(), api.front.observe() as regs:
                same(op.project(single, ids[:1]), want[:8])
                assert not op.project(single, bad).view(torch.int16).any()
                with api.warp_signs(False):
                    same(op.project(single, ids[:1]), want[:8])
                same(op.project(data, ids), want)
            assert regs == [
                family + suffix + "_" + side
                for suffix in ("_warp", "_warp", "_token", "")
            ]
            assert not api._WARP_SIGNS.get()
            with pytest.raises(TypeError), api.warp_signs():
                raise TypeError("nested capture failed")
            assert not api._WARP_SIGNS.get()
            with pytest.raises(ValueError), api.warp_signs(1):
                pass
    act = torch.nn.functional.silu
    gate, value = dense(x, ids, gold[0]).chunk(2, -1)
    expected = dense(act(gate) * value, ids, gold[1])
    with api.front.observe() as calls:
        same(api.grouped(x, ids, *ops, act), expected)
    assert calls == ["lane_jobs", family + "_batch_up", family + "_batch_down"]
    with pytest.raises(ValueError):
        api.grouped(x, ids, ops[0], bases[1], act)
    with pytest.raises(ValueError):
        api._panel(binding, x, ids, bases[0], ops[1])


@pytest.mark.parametrize("quint", [False, True], ids=["dual84", "quint84"])
def test_every_multiplier(gb10, same, quint):
    api = import_module(gb10.__name__ + ".lane_tables")
    # Every BF16 multiplicand c+0x3f00, every tag, and all four symbols.
    dev = torch.device("cuda", torch.cuda.current_device())
    enc = api.Encoder(levels().to(dev), walsh=True, sign128=True)
    ids = torch.arange(8, device=dev).view(1, -1)
    for m, k in ((1024, 2048), (2048, 512)):
        raw, tags = (t.to(dev) for t in samples(8, m, k))
        grid = banks(dev)
        base = enc.pack(raw, radix84=True)
        weight = unpack(raw, tags, grid)
        x = torch.randn((1 if k == 2048 else 8, k), device=dev, dtype=torch.bfloat16)
        step = 8 * m // 128
        for offset in range(0, 256, step):
            codes = torch.arange(offset, offset + step, device=dev).byte().view(8, -1)
            op = (
                api.quintets(raw, codes, grid)
                if quint
                else api.dual_stripes(base, codes, grid)
            )
            w = scaled(weight, codes)
            answer = dense(x, ids, w)
            same(op.project(x, ids), answer)
            with api.single_route_tables():
                same(op.project(x, ids), answer)
                with api.warp_signs():
                    same(op.project(x, ids), answer)
                    with api.quint_warps(token=(4, 4)):
                        same(op.project(x, ids), answer)
                for name in ("digits", "mul", "pair16", "pair8", "pair16d", "pair8d"):
                    with api.quint_digits(name), api.quint_warps(token=(4, 8)):
                        same(op.project(x, ids), answer)


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_all_pair_selectors(gb10, same, m, k):
    """Place all 84 * 4**8 combinations in real matrix products."""
    from test_radix84 import deposit

    api = import_module(gb10.__name__ + ".lane_tables")
    dev = torch.device("cuda", torch.cuda.current_device())
    ids = torch.arange(8, device=dev).view(1, -1)
    rng = torch.Generator(device=dev).manual_seed(7891 + k)
    # Give each bank four distinct, ordered and exactly representable levels.
    shift = torch.arange(84, device=dev)[:, None]
    anchors = torch.tensor([-212, -98, 16, 132], device=dev)
    grid = ((shift + anchors).view(42, 8) / 256).bfloat16()
    codes = torch.full((8, m // 128), 128, dtype=torch.uint8, device=dev)
    stride = 8 * m * (k // 8)
    for base in range(0, 84 * 65536, stride):
        index = torch.arange(base, base + stride, device=dev, dtype=torch.int32).view(
            8, m, k // 8
        )
        tags = (index >> 16) % 84
        selectors = sum(((index >> (2 * i)) & 3) << (4 * i) for i in range(8))
        raw = selectors | deposit(tags)
        op = api.quintets(raw, codes, grid)
        x = torch.randn(
            (1 if k == 2048 else 8, k), generator=rng, dtype=torch.bfloat16, device=dev
        )
        expected = dense(x, ids, unpack(raw, tags, grid))
        with api.single_route_tables(), api.quint_warps(token=(4, 8)):
            for mode in ("token", "pair16", "pair8", "pair16d", "pair8d"):
                with api.quint_digits(mode):
                    same(op.project(x, ids), expected)
