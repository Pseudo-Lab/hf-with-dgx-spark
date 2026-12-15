"""Numerical invariants of the GB10 target. Never use approximate comparisons."""

from importlib import import_module
from itertools import combinations, product
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


def random(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def stream(kernel):
    return import_module(kernel.__name__ + ".stream")


@pytest.mark.parametrize("width", range(2, 9))
def test_decisions(kernel, width):
    choose = stream(kernel).accepted
    for eos in [248044, 248046]:
        gold = [1 + j for j in range(width)]
        for flags in product([False, True], repeat=width - 1):
            wrong = flags.index(False) if False in flags else width - 1
            for end in range(width + 1):
                target = gold.copy()
                if end < width:
                    target[end] = eos
                guesses = [
                    x if hit else 11 for x, hit in zip(target[:-1], flags, strict=True)
                ]
                assert choose(guesses, target, False) == min(wrong + 1, end + 1, width)
                assert choose(guesses, target, True) == wrong + 1
    with pytest.raises(ValueError):
        choose([1], [1], True)


@pytest.mark.parametrize(
    "bits,group,compact",
    [
        (2, 32, True),
        (2, 128, True),
        (3, 64, True),
        (3, 128, False),
        (4, 64, True),
        (4, 64, False),
        (12, 128, False),
    ],
)
def test_fragment_layout(gb10, bits, group, compact, same):
    device = torch.device("cuda", torch.cuda.current_device())
    gb10.checks.qualify(device, bits, group, compact, fragments=True)
    for _, m, k in gb10.checks.PROJECTIONS:
        a = random(8, m, k)
        exact = bits == 12
        w = (
            gb10.lossless.encode(a)
            if exact
            else gb10.pack(a, bits, group=group, compact=compact)
        )
        decode = gb10.kernels.loss_frag if exact else gb10.kernels.fragments
        ref = w.reference()
        size = w.nbytes
        decode.transform(w)
        decode.transform(w)
        assert w.nbytes == size
        same(ref[2:4], w.reference(2, 4))
        same(ref[:0], w.reference(1, 1))
        same(ref, gb10.kernels.unpack(w))
        ids = torch.randint(8, (4, 8), device=device)
        for offset in (0, 1, 2, 4, 8):
            x = random((4 if k == 2048 else 32) * k + offset)[offset:].reshape(-1, k)
            if k == 512 and offset % 8:
                with pytest.raises(ValueError, match="aligned"):
                    gb10.kernels.project(x, w, ids)
                continue
            out = gb10.kernels.project(x, w, ids)
            vals = x.repeat_interleave(8, 0) if k == 2048 else x
            same(out, torch.bmm(ref[ids.flatten()], vals.unsqueeze(-1)).squeeze(-1))


@pytest.mark.parametrize(
    "shape", [(8192, 2048), (4096, 2048), (2048, 4096), (256, 8192), (8192, 256)]
)
@pytest.mark.parametrize("exact", [True, False])
def test_projection_blocks(gb10, shape, exact, same):
    m, k = shape
    a = random(*gb10.dense.tiled(m, k))
    w = gb10.lossless.encode(a) if exact else gb10.pack(a, 4, group=32)
    ref = w.reference().view(m, k)
    expected_size = w.nbytes
    hc = shape in gb10.dense.HYPER
    if hc:
        (gb10.kernels.loss_frag if exact else gb10.kernels.fragments).transform(w)
    else:
        gb10.lanes.transform(w)
    same(w.reference().view(m, k), ref)
    same(gb10.kernels.unpack(w).view(m, k), ref)
    assert expected_size == w.nbytes
    layer = gb10.PackedLinear(w)
    for n in range(1, 17 if hc else 9):
        x = random(n, 1, k)
        target = torch.cat([F.linear(row, ref) for row in x.split(1)])
        y = gb10.hyper.block(x, w) if hc else gb10.lanes.gemv(x, w)
        same(y, target)
    for i in (1, 5):
        x = random(k + i)[i:].view(1, 1, k)
        same(layer(x), F.linear(x.contiguous().clone(), ref))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 8])
def test_small_products(gb10, same, n):
    api = stream(gb10).target
    for op, m, k in ((api.small.shared, 1, 2048), (api.small.inj, 4, 8192)):
        x, w = random(n, 1, k), random(m, k)
        for _ in range(8):
            x.normal_()
            y = op(x, w)
            same(y, torch.cat([F.linear(v, w) for v in x.split(1)]).view_as(y))

    def matrix(rows):
        return SimpleNamespace(weight=random(rows, 2048))

    layer = SimpleNamespace(in_proj_a=matrix(32), in_proj_b=matrix(32))
    x = random(n, 1, 2048)
    actual = api.small.coefficients(layer, x)
    expected = []
    for v in x.split(1):
        expected.append(
            torch.stack(
                [
                    F.linear(v, op.weight).view(-1)
                    for op in (layer.in_proj_a, layer.in_proj_b)
                ]
            )
        )
    same(actual, torch.stack(expected))
    shared = SimpleNamespace(gate_proj=matrix(512), up_proj=matrix(512))
    router = matrix(256)
    silu = F.silu(torch.arange(65536, device="cuda").short().view(torch.bfloat16))
    u, logits = api.moe.front(x, shared, router, silu)

    def project(op):
        return torch.cat([F.linear(v, op.weight) for v in x.split(1)]).view(n, -1)

    same(u, F.silu(project(shared.gate_proj)) * project(shared.up_proj))
    same(logits, project(router))


def test_moe_sum_order_and_negative_zero(gb10, same):
    moe = stream(gb10).target.moe
    n = 3
    y = random(n, 8, 2048)
    weights = random(n, 8)
    shared = random(n, 2048)
    w = random(n, 1)
    tab = torch.arange(65536, device="cuda").short().view(torch.bfloat16).sigmoid()
    y[0].zero_()
    weights[:2].fill_(1)
    shared[0].zero_()
    # Every three-way cancellation with the small term in all three places.
    col = 0
    for triple in combinations(range(8), 3):
        for p in range(3):
            v = [1.0, -1.0]
            v.insert(p, 2.0**-40)
            y[0, list(triple), col] = torch.tensor(v, device=y.device, dtype=y.dtype)
            col += 1
    y[1].fill_(-0.0)
    shared[1].fill_(-0.0)
    expected = (
        torch.cat(
            [
                (a * b[:, :, None]).sum(1)
                for a, b in zip(y.split(1), weights.split(1), strict=True)
            ]
        )
        + w.sigmoid() * shared
    )
    out = torch.empty_like(shared)
    moe._combine[(16, n)](
        y, weights, shared, w, tab, out, num_warps=1, enable_fp_fusion=False
    )
    same(out, expected)


@pytest.mark.parametrize(
    "shape",
    [(8192, 2048), (4096, 2048), (2048, 4096), (256, 8192), (8192, 256), (2560, 2048)],
)
def test_int8_projection(gb10, same, shape):
    p = gb10.dense.symmetric
    m, k = shape
    count = 1 if m == 2560 else gb10.dense.tiled(m, k)[0]
    x = random(count, m, k)
    x[0, 0] = 0.0
    x[0, 1, :128].fill_(-(2.0**-32))
    x[0, 2, ::32] = 32
    w = p.pack(x)
    assert w.nbytes == x.numel() + x.numel() // 64
    ref = w.reference()
    same(gb10.kernels.unpack(w), ref)
    hc = shape in gb10.dense.HYPER
    p.transform(w, fragments=hc)
    p.transform(w, fragments=hc)
    with pytest.raises(ValueError):
        p.transform(w, fragments=not hc)
    same(w.reference(), ref)
    same(w.reference(0, 0), ref[:0])
    same(w.reference(1, 2), ref[1:2])
    same(gb10.kernels.unpack(w), ref)
    for n in range(1, 17 if hc else 9):
        v = random(n, 1, k)
        out = gb10.hyper.block(v, w) if hc else gb10.lanes.gemv(v, w)
        target = torch.cat([F.linear(row, ref.view(-1, k)) for row in v.split(1)])
        same(out, target)


@pytest.mark.parametrize("n", range(1, 9))
def test_index_products(gb10, same, n):
    def layer(m):
        return SimpleNamespace(weight=random(m, 2048))

    op = SimpleNamespace(
        k_proj=layer(512),
        v_proj=layer(512),
        indexer=SimpleNamespace(index_qk_proj=layer(640)),
    )
    for _ in range(3):
        x = random(n, 1, 2048)
        kv, keys = stream(gb10).target.moe.projections(op, x)

        def ref(w, x=x):
            return torch.cat([F.linear(v, w.weight) for v in x.split(1)]).view(n, -1)

        same(kv, torch.cat([ref(op.k_proj), ref(op.v_proj)], -1))
        same(keys, ref(op.indexer.index_qk_proj)[:, 512:])


@pytest.mark.parametrize("bits", [2, 3, 4, 12])
@pytest.mark.parametrize("direction", [0, 1])
def test_shared_expert_across_verified_positions(gb10, same, bits, direction):
    # Model all, none and nonadjacent reuse. Top-8 order can differ even
    # when two positions choose exactly the same set of experts.
    fragments = gb10.kernels.fragments
    _, m, k = gb10.checks.PROJECTIONS[direction]
    x = random(16, m, k)
    if bits == 12:
        w = gb10.lossless.encode(x)
        fmt = gb10.kernels.loss_frag
    else:
        w = gb10.pack(x, bits, group=64, compact=True, starts=1, steps=1)
        fmt = fragments
    fmt.transform(w)
    for n in range(2, 9):
        for pattern in range(3):
            if pattern == 0:
                ids = torch.stack(
                    [torch.randperm(8, device=x.device) for _ in range(n)]
                )
            elif pattern == 1:
                ids = torch.stack(
                    [torch.randperm(8, device=x.device) + 8 * (i % 2) for i in range(n)]
                )
            else:
                ids = torch.stack(
                    [torch.randperm(16, device=x.device)[:8] for _ in range(n)]
                )
            index = fragments.coalesce(ids)
            slots = index[index[:, 0] >= 0]
            assert slots.size(0) == ids.unique().numel()
            assert slots[:, 0].unique().numel() == slots.size(0)
            for slot in slots:
                mask = slot[1:] >= 0
                loc = slot[1:][mask].long()
                assert (ids.view(-1)[loc] == slot[0]).all()
                assert (loc // 8 == torch.where(mask)[0]).all()
            v = random(n if direction == 0 else n * 8, k)
            ref = fmt.project(v, w, ids)
            output = fmt.project(v, w, ids, mapped=index)
            same(output, ref)
    with pytest.raises(ValueError):
        fragments.coalesce(ids[:, :7])


@pytest.mark.parametrize("bits", [3, 12])
def test_gate_product_alignment(gb10, bits, same):
    # Up accepts offset hidden states. The gated down input is a fresh
    # allocation, including for sorted routes, as in batched_mm.
    gb10.checks.qualify(
        torch.device("cuda", torch.cuda.current_device()),
        bits,
        64 if bits == 3 else 128,
        bits == 3,
        fragments=True,
    )

    def projection(m, k):
        w = random(8, m, k)
        if bits == 12:
            q = gb10.lossless.encode(w)
            gb10.kernels.loss_frag.transform(q)
        else:
            q = gb10.pack(w, bits, group=64, compact=True, steps=1, starts=1)
            gb10.kernels.fragments.transform(q)
        return q

    up, down = projection(1024, 2048), projection(2048, 512)
    layer = SimpleNamespace(
        act_fn=F.silu, config=SimpleNamespace(_experts_implementation="auto")
    )
    experts = gb10.model.PackedExperts(layer, up, down)
    u, d = up.reference(), down.reference()
    for n in (1, 2, 3, 12):
        ids = torch.randint(8, (n, 8), device="cuda")
        p = random(n, 8)
        x = random(n * 2048 + 1)[1:].view(n, 2048)
        y = torch.bmm(
            u[ids.flatten()], x.repeat_interleave(8, 0).unsqueeze(-1)
        ).squeeze(-1)
        a, b = y.chunk(2, -1)
        z = torch.bmm(d[ids.flatten()], (F.silu(a) * b).unsqueeze(-1))
        expected = (z.view(n, 8, 2048) * p.unsqueeze(-1)).sum(1)
        same(experts(x, ids, p), expected)


@pytest.mark.parametrize("n", range(1, 9))
def test_shared_projection_order(gb10, n, same):
    moe = stream(gb10).target.moe
    w = random(2048, 512)
    x = random(n, 512)
    x[0].fill_(1)
    # Separate multiple cancellation depths, both inside a 16-product
    # lane and at the five distances used by the final reduction.
    w[:192].zero_()
    cases = (
        (0, 1, 2),
        (0, 15, 256),
        (15, 256, 16),
        (0, 16, 32),
        (0, 256, 128),
        (0, 128, 64),
        (0, 64, 32),
        (0, 32, 16),
    )
    for i, columns in enumerate(cases):
        for j in range(3):
            pattern = [1.0, -1.0]
            pattern.insert(j, 2.0**-40)
            w[3 * i + j, list(columns)] = torch.tensor(
                pattern, device=w.device, dtype=w.dtype
            )
    w[100].fill_(-0.0)
    w[192:] *= torch.exp2(torch.randint(-21, 19, (512,), device=x.device).float())
    target = torch.cat([F.linear(v, w) for v in x.split(1)])
    same(moe.down(x, w), target)


@pytest.mark.parametrize("n", range(1, 9))
def test_ordered_ngram_projections(gb10, same, n):
    api = stream(gb10).target.lexical
    keys = random(8192, 2048)
    values = random(2048, 2048)
    x = random(n, 1, 2048)
    for i in range(3):
        x.normal_()
        if i == 2:
            x *= torch.exp2(torch.randint(-21, 19, (2048,), device=x.device).float())
        ref = torch.cat(
            [
                torch.cat((F.linear(row, keys), F.linear(row, values)), -1)
                for row in x.split(1)
            ]
        )
        same(api.projections(x, keys, values), ref)


def test_variable_proposal_width(kernel):
    choose = kernel.parallel.width_for
    assert choose([0.0] * 7, 128) == 2
    assert choose([1.0] * 7, 128) == 8
    assert choose([1, 1, 1, 0, 1, 1, 1], 7) == 4
    assert choose([1.0, float("nan")] + [1.0] * 5, 128) == 2
    for room in range(2, 12):
        assert choose([1.0] * 7, room) == max(
            k for k in kernel.parallel.WIDTHS if k <= room
        )
        for probabilities in product([0.05, 0.95], repeat=7):
            assert 2 <= choose(probabilities, room) <= room
    for n, r in [(7, 1), (6, 8), (8, 16)]:
        with pytest.raises(ValueError):
            choose([1.0] * n, r)
