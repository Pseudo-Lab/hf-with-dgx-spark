"""Scaled five-digit packets, including the border of each 128-row stripe."""

from dataclasses import replace
from importlib import import_module

import pytest
import torch
from test_radix84 import levels, samples


def dense(data, ids, gold):
    x = data.repeat_interleave(8, 0) if data.size(-1) == 2048 else data
    return torch.cat(
        [
            torch.bmm(gold[key], row.unsqueeze(-1)).squeeze(-1)
            for key, row in zip(ids, x.split(8), strict=True)
        ]
    )


def explicit(raw, enc, codes, api):
    w = api.reference(raw, enc.levels, walsh=True, sign128=True)
    factors = (codes.to(torch.int16) + 0x3F00).view(torch.bfloat16)
    return (
        w.float() * factors.repeat_interleave(128, 1).unsqueeze(-1).float()
    ).bfloat16()


def test_stripe_routes(gb10, same):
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
        raw = samples(8, m, k)[0].to(dev)
        base = enc.pack(raw, radix84=True)
        codes = (37 * torch.arange(8 * m // 128, device=dev)).byte().view(8, -1)
        codes[0, :4] = torch.tensor([0, 127, 128, 129], device=dev, dtype=torch.uint8)
        codes[-1, -1] = 255
        op = api.scale_stripes(base, codes)
        assert op.low.data_ptr() == base.low.data_ptr()
        assert op.table.nbytes == 2048 + codes.numel()
        view = nested.Expert(op, grouped=True).view()
        assert view.striped and view.radix84
        gold.append(explicit(raw, enc, codes, api))
        codes.zero_()
        for bad in (codes[:-1], codes.float(), codes.flatten(), None):
            with pytest.raises(ValueError):
                api.scale_stripes(base, bad)
        with pytest.raises(ValueError):
            api.scale_stripes(op, codes)
        unaligned = torch.empty(op.table.numel() + 2, device=dev, dtype=torch.int32)[2:]
        for bad in (
            replace(op, table=unaligned),
            replace(op, table=op.table[:-1]),
            replace(op, striped=False),
            replace(op, radix84=False),
            replace(op, striped=1),
        ):
            with pytest.raises(ValueError):
                bad.validate()
        with pytest.raises(ValueError):
            nested.Expert(op, stream=True)
        bases.append(base)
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
            "stripe84" + suffix + "_" + side for suffix in ("", "_token", "_vector")
        ]
        bad = ids[:1].clone()
        bad[0] = torch.tensor(
            [-1, 8, 256, -(2**63), 2**32, 9, 2**60, 2**31], device=dev
        )
        with api.single_route_tables():
            assert not op.project(single, bad).view(torch.int16).any()
    act = torch.nn.functional.silu
    gate, value = dense(x, ids, gold[0]).chunk(2, -1)
    expected = dense(act(gate) * value, ids, gold[1])
    with api.front.observe() as calls:
        same(api.grouped(x, ids, *ops, act), expected)
    assert calls == ["lane_jobs", "stripe84_batch_up", "stripe84_batch_down"]
    with pytest.raises(ValueError):
        api.grouped(x, ids, ops[0], bases[1], act)
    with pytest.raises(ValueError):
        api._panel(binding, x, ids, bases[0], ops[1])


def test_every_multiplier(gb10, same):
    api = import_module(gb10.__name__ + ".lane_tables")
    # Every BF16 multiplicand c+0x3f00, every tag, and all four symbols.
    dev = torch.device("cuda", torch.cuda.current_device())
    enc = api.Encoder(levels().to(dev), walsh=True, sign128=True)
    ids = torch.arange(8, device=dev).view(1, -1)
    for m, k in ((1024, 2048), (2048, 512)):
        raw = samples(8, m, k)[0].to(dev)
        base = enc.pack(raw, radix84=True)
        weight = api.reference(raw, enc.levels, walsh=True, sign128=True)
        x = torch.randn((1 if k == 2048 else 8, k), device=dev, dtype=torch.bfloat16)
        step = 8 * m // 128
        for offset in range(0, 256, step):
            codes = torch.arange(offset, offset + step, device=dev).byte().view(8, -1)
            op = api.scale_stripes(base, codes)
            factors = (codes.to(torch.int16) + 0x3F00).view(torch.bfloat16)
            w = (
                weight.float() * factors.repeat_interleave(128, 1).unsqueeze(-1).float()
            ).bfloat16()
            answer = dense(x, ids, w)
            same(op.project(x, ids), answer)
            with api.single_route_tables():
                same(op.project(x, ids), answer)
