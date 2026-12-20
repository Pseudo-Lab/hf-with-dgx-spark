"""Bitwise checks for exception positions, host bytes and direct/batch MMA."""

from dataclasses import replace
from importlib import import_module

import pytest
import torch


def markers(limit, dev):
    # Build every legal word independently from the radix of the low selectors.
    words = []
    for i in range(limit):
        tag, q = divmod(i, 4 if limit == 320 else 16)
        word = sum(((tag >> b) & 1) << (4 * b + 3) for b in range(7))
        words.append(word | (q % 8) | ((q // 8) << 4))
    return torch.tensor(words, dtype=torch.int32, device=dev)


def tables(dev):
    values = torch.linspace(-0.075, 0.085, 512, device=dev).view(64, 8).bfloat16()
    return torch.stack((values, -values), dim=1).view(128, 8)


def independent(mod, codes, levels, side):
    # Reverse the lane permutation and replace markers by exact integer
    # lookup against a separately generated, sorted vocabulary.
    base = mod.lanes.reference(codes, levels, walsh=True, sign128=True)
    length = side.shape[1]
    vocab = markers(length, codes.device)
    v, index = vocab.sort()
    for y, w, bank in zip(base, codes, side, strict=True):
        pos = torch.searchsorted(v, w).clamp(max=length - 1)
        i, j = torch.where(v[pos] == w)
        selected = bank[index[pos[i, j]]]
        c = (j // 4) * 32 + 2 * (j % 4)
        for b in range(8):
            y[i, c + 8 * (b // 2) + b % 2] = selected[:, b]
    return base


@pytest.mark.parametrize("limit", [320, 2048])
def test_format(kernel, limit, same):
    mod = import_module(kernel.__name__ + ".exception_tables")
    same(markers(limit, "cpu"), mod._markers(limit, "cpu"))
    raw = torch.full((1, 2048, 64), 0x15555555, dtype=torch.int32)
    raw[0, 0, 0] = 0
    raw[0, -1, -1] = markers(limit, "cpu")[-1]
    v = tables("cpu")
    y = mod.lanes.reference(raw, v, walsh=True, sign128=True)
    x = y.clone()
    # A tie across more than 1119 equal errors must favor earlier columns.
    x.zero_()
    x.view(-1)[-1] = -0.0
    code, side, pages = mod._select(raw, x, y, limit)
    restored = independent(mod, code, v, side)
    if limit == 320:
        assert pages is None
        same(restored[:, 0, 0], x[:, 0, 0])
        same(restored[:, -1, -1], x[:, -1, -1])
    else:
        assert pages.shape == (1, 2254)
        same(restored, mod.from_pages(y, pages))
        gap = (x.float() - y.float()).abs().flatten()
        picked = gap.argsort(descending=True, stable=True)[:1119]
        ref = y.clone()
        ref.view(-1)[picked] = x.flatten()[picked]
        same(restored, ref)
        for p in (0, 16, 17):
            bad = pages.clone()
            if p == 0:
                bad[0, p] = -1
            elif p == 16:
                bad[0, p] = bad[0, p + 2]
            else:
                bad[0, p] = 32767
            with pytest.raises(ValueError):
                mod.from_pages(y, bad)
    with pytest.raises(ValueError):
        mod._select(torch.zeros_like(raw), x, y, limit)


def test_bad_shapes(kernel):
    mod = import_module(kernel.__name__ + ".exception_tables")
    scores = torch.tensor([[1.0, 3.0, 2.0, 2.0], [4.0, 1.0, 1.0, 1.0]])
    assert mod._best(scores, 2).tolist() == [[1, 2], [0, 1]]
    for value in [False, 0, -1, 512, 320.0]:
        with pytest.raises(ValueError):
            mod._capacity(value)


@pytest.mark.parametrize("limit", [320, 2048])
def test_exception_routes(gb10, limit, same):
    mod = import_module(gb10.__name__ + ".exception_tables")
    nested = import_module(gb10.__name__ + ".nested")
    v = tables("cuda")
    enc = mod.lanes.Encoder(v, walsh=True, sign128=True)
    packed = []
    for m, k in ((1024, 2048), (2048, 512)):
        x = (torch.randn((3, m, k), device="cuda") * 0.042).bfloat16()
        x[0, 0, 0] = -0.0
        raw = enc.encode(x)
        raw[:, 0, 0] = 0
        raw[:, -1, -1] = markers(limit, x.device)[-1]
        codes, side, pages = mod.repairs(enc, raw, x, limit=limit)
        base = mod.lanes.reference(raw, v, walsh=True, sign128=True)
        gold = independent(mod, codes, v, side)
        if limit == 2048:
            same(gold, mod.from_pages(base, pages))
        else:
            same(gold[:, 0, 0], x[:, 0, 0])
            same(gold[:, -1, -1], x[:, -1, -1])
            gap0 = (base.float() - x.float()).square().sum()
            assert (gold.float() - x.float()).square().sum() < gap0
            bad = codes.clone()
            bad[0, 0, 0] = sum(1 << (j * 4 + 3) for j in range(7))
            with pytest.raises(ValueError):
                mod.pack(enc, bad, side)
        op = mod.pack(enc, codes, side)
        assert op.low.nbytes == x.numel() * 31 // 64 + len(x) * limit * 16
        packed.append(op)
        with pytest.raises(ValueError):
            nested.Expert(op, stream=True)
        with pytest.raises(ValueError):
            nested.Expert(op, panel=True)
        for damaged in (
            replace(op, low=op.low[:-1]),
            replace(op, exceptions=0),
            replace(op, exceptions=100),
            replace(op, sign128=False),
            replace(op, padded=True),
        ):
            with pytest.raises(ValueError):
                damaged.validate()
        expert = nested.Expert(op, grouped=True)
        for n in (1, 3):
            ids = torch.randint(3, (n, 8), device=x.device)
            ids[0, :3] = torch.arange(3, device=x.device)
            data = torch.randn(
                (n if k == 2048 else n * 8, k), device=x.device, dtype=torch.bfloat16
            )
            vectors = data.repeat_interleave(8, 0) if k == 2048 else data
            target = torch.cat(
                [
                    torch.bmm(gold[r], z.unsqueeze(-1)).squeeze(-1)
                    for r, z in zip(ids, vectors.split(8), strict=True)
                ]
            )
            op_name = op._format()
            suffix = "_up" if k == 2048 else "_down"
            # An eight-byte aligned slice is valid for the general kernel.
            # The token kernel requires two 128-bit loads of its table row.
            view = torch.empty(514, device=x.device, dtype=torch.int32)[2:]
            view.copy_(op.table)
            assert view.data_ptr() % 16 == 8
            with mod.lanes.single_route_tables(), mod.lanes.front.observe() as events:
                same(expert.view().project(data, ids), target)
                same(replace(op, table=view).project(data, ids), target)
            name = op_name + ("_token" if n == 1 else "") + suffix
            assert events == [name, op_name + suffix]
            with (
                mod.lanes.single_route_tables(down_only=True),
                mod.lanes.front.observe() as events,
            ):
                same(expert.view().project(data, ids), target)
            assert events == [name if k == 512 else op_name + suffix]
            if n == 1:
                with mod.lanes.single_route_tables():
                    invalid = torch.tensor(
                        [[-1, 3, 256, 2**31, 2**32, -(2**63), 2**48, 4]],
                        device=ids.device,
                    )
                    assert not op.project(data, invalid).view(torch.int16).any()
            with pytest.raises(ValueError):
                op.project(data, ids, stream=True)
    act = torch.nn.functional.silu
    for n in (2, 49, 129):
        ids = torch.randint(3, (n, 8), device="cuda")
        ids[0, :5] = torch.tensor([-1, 2**32, 3, 256, -(2**63)], device="cuda")
        data = torch.randn((n, 2048), device="cuda", dtype=torch.bfloat16)
        scores = torch.rand((n, 8), device="cuda").softmax(1).bfloat16()

        def route(grouped, data=data, ids=ids, scores=scores):
            return nested.routed(
                data,
                ids,
                scores,
                *(nested.Expert(w, grouped=grouped) for w in packed),
                act,
            )

        same(route(True), route(False))
        if n == 49:
            gate, value = packed[0].project(data, ids).chunk(2, -1)
            ref = packed[1].project(act(gate) * value, ids)
            same(mod.lanes.grouped(data, ids, *packed, act), ref)
            assert not ref[:5].view(torch.int16).any()
