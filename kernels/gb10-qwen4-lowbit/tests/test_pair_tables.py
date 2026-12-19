"""Independent CPU assignments and bitwise checks of pair-table CUDA Rust."""

from dataclasses import replace
from importlib import import_module

import pytest
import torch


def grid(bits):
    rng = torch.Generator().manual_seed(987100 + bits)
    book = (
        torch.randn(16, 16 if bits == 2 else 64, 2, generator=rng) * 0.12
    ).bfloat16()
    book[:, 0, 0] = -0.0
    book[0, 0, 1] = 0.0
    book[0, 1] = book[0, 0]
    book[1] = book[0]
    book[3] = book[2]
    return book


def slow(x, levels):
    # Row-major CPU loops over the books. Materialize rounded differences,
    # squares and sums separately. The first tie wins in both dimensions.
    src = x.float().reshape(-1, 4, 4, 2).transpose(1, 2).reshape(-1, 4, 2)
    costs = []
    codes = []
    for i, book in enumerate(levels):
        d = (src[:, :, None, :] - book.float()).square()
        err, code = (d[..., 0] + d[..., 1]).min(-1)
        costs.append(err[:, 0] + err[:, 1] + err[:, 2] + err[:, 3])
        word = torch.full_like(code[:, 0], i << 24)
        for j in range(4):
            word |= (code[:, j] & 15) << (4 * j)
            word |= (code[:, j] >> 4) << (16 + 2 * j)
        codes.append(word)
    winner = torch.stack(costs).argmin(0)
    return (
        torch.stack(codes)[winner, torch.arange(len(src))].int().view(*x.shape[:2], -1)
    )


@pytest.mark.parametrize("bits", [2, 3])
def test_assign(gb10, same, bits):
    mod = import_module(gb10.__name__ + ".pair_tables")
    v = grid(bits)
    op = mod.Encoder(v.cuda())
    mags = torch.arange(0x4101).short().view(torch.bfloat16)
    x = (
        torch.cat(
            (
                mags,
                -mags,
                torch.zeros(18 * 2048 - 2 * len(mags)),
                torch.randn(2 * 2048).mul_(0.15).bfloat16(),
            )
        )
        .bfloat16()
        .view(1, -1, 2048)
    )
    x[:, -2, :32] = -0.0
    result = op.encode(x.cuda()).cpu()
    same(result, slow(x, v))
    assert (result[:, -2, :4] == 0).all()
    same(result.reshape(1, -1, 64), op.encode(x.reshape(1, -1, 512).cuda()).cpu())
    for bad in (float("inf"), -float("inf"), float("nan"), 8.125):
        wrong = x.cuda()
        wrong[0, -1, -1] = bad
        with pytest.raises(ValueError):
            op.encode(wrong)
        with pytest.raises(ValueError):
            mod.Encoder(v.cuda().fill_(bad))
    for bad in (
        x.cuda().float(),
        x[:, :, :256].contiguous().cuda(),
        x.cuda().expand(257, -1, -1),
        x.cuda()[:, :0],
    ):
        with pytest.raises(ValueError):
            op.encode(bad)
    op.table = op.table[:-1]
    with pytest.raises(ValueError):
        op.encode(x.cuda())


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_projection(gb10, same, bits, m, k):
    mod = import_module(gb10.__name__ + ".pair_tables")
    nested = import_module(gb10.__name__ + ".nested")
    v = grid(bits).cuda()
    enc = mod.Encoder(v)
    e = 3
    raw = torch.randint(
        -(2**31), 2**31, (e, m, k // 8), dtype=torch.int32, device="cuda"
    )
    raw[0, 0, 0] = -1
    raw[0, 0, 1] = 0
    gold = mod.reference(raw, v)
    same(gold[0, 0, :2], v[-1, -1])
    same(gold[0, 0, 2:4], v[0, 0])
    mask = 0x0FFFFFFF if bits == 3 else 0x0F00FFFF
    same(gold, mod.reference(raw & mask, v))
    for padded in (False, True):
        op = enc.pack(raw, padded=padded)
        assert op.table.nbytes == (4096 if padded or bits == 3 else 1024)
        assert op.low.nbytes == e * m * k * (8 if padded else 2 * bits + 1) // 16
        proxy = nested.Expert(op)
        assert proxy.view().pairs is True
        for n in (1, 4, 8, 16):
            labels = torch.randint(e, (n, 8), device="cuda")
            labels[0, :3] = torch.arange(e, device="cuda")
            x = torch.randn(
                (n if k == 2048 else 8 * n, k), device="cuda", dtype=torch.bfloat16
            )
            repeated = x.repeat_interleave(8, 0) if k == 2048 else x
            ref = torch.cat(
                [
                    torch.bmm(gold[r], z.unsqueeze(-1)).squeeze(-1)
                    for r, z in zip(labels, repeated.split(8), strict=True)
                ]
            )
            same(proxy.view().project(x, labels), ref)
            labels[0, :5] = torch.tensor([e, 2**32, -1, -(2**63), 255], device="cuda")
            mixed = op.project(x, labels)
            assert not mixed[:5].view(torch.int16).any()
            same(mixed[5:], ref[5:])
        for bad in (
            replace(op, bits=4),
            replace(op, pairs=False),
            replace(op, pairs=1),
            replace(op, low=op.low[:-1]),
            replace(op, padded=not padded),
            replace(op, table=op.table[:-1]),
        ):
            with pytest.raises(ValueError):
                bad.validate()
        with pytest.raises(ValueError):
            op.project(x, labels, stream=True)
        with pytest.raises(ValueError):
            nested.Expert(op, stream=True)
        with pytest.raises(ValueError):
            enc.pack(raw, padded=0)


@pytest.mark.parametrize("bits", [2, 3])
def test_grouped(gb10, same, bits):
    mod = import_module(gb10.__name__ + ".pair_tables")
    nested = import_module(gb10.__name__ + ".nested")
    enc = mod.Encoder(grid(bits).cuda())
    packed = []
    wide = []
    for m, k in ((1024, 2048), (2048, 512)):
        raw = enc.encode(
            torch.randn((3, m, k), device="cuda", dtype=torch.bfloat16) * 0.045
        )
        packed.append(enc.pack(raw))
        wide.append(enc.pack(raw, padded=True))
    act = torch.nn.functional.silu
    pair = [nested.Expert(op, grouped=True) for op in packed]
    carrier = [nested.Expert(op) for op in wide]

    def run(experts):
        return nested.routed(data, ids, scores, *experts, act)

    for n in (2, 9, 49, 129, 2048, 1):
        data = torch.randn((n, 2048), device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(3, (n, 8), device="cuda")
        ids[0, :4] = torch.tensor([-1, 2**32, 3, -(2**63)], device="cuda")
        if n == 2048:
            ids[1:] = 2
        scores = torch.rand(n, 8, device="cuda").softmax(1).bfloat16()
        same(run(pair), run(carrier))
        if n == 49:
            same(
                mod.lane.grouped(data, ids, *packed, act),
                mod.lane.grouped(data, ids, *wide, act),
            )
            scalar = replace(packed[0], pairs=False, table=packed[0].table[:64])
            with pytest.raises(ValueError):
                mod.lane.grouped(data, ids, scalar, packed[1], act)
            with pytest.raises(ValueError):
                run([nested.Expert(scalar, grouped=True), pair[1]])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(pair)
    graph = torch.cuda.CUDAGraph()
    with (
        gb10.front.observe(graph_only=True) as calls,
        torch.cuda.graph(graph, stream=stream),
    ):
        with pytest.raises(ValueError):
            run(pair)
        token = gb10.checks._CAPTURING.set(True)
        try:
            output = run(pair)
        finally:
            gb10.checks._CAPTURING.reset(token)
    torch.cuda.current_stream().wait_stream(stream)
    assert [s for s in calls if s.startswith("pair")] == [
        f"pair{bits}5_up",
        f"pair{bits}5_down",
    ]
    for i in range(3):
        if i == 1:
            data[:, ::31] = -0.0
            ids.fill_(1)
        if i == 2:
            data.mul_(2.0**-126)
        output.fill_(float("nan"))
        graph.replay()
        same(output, run(carrier))
