"""Disjoint scalar, pair, fragment, and ordered GEMM checks for TCQ."""

import numpy as np
import pytest
import torch


def _walk(values, bits, levels, cyclic=False):
    prev = ((values[-2] << bits) | values[-1]) & 15 if cyclic else 0
    out = []
    for c in values:
        word = (prev << bits) + c
        out.append(levels[word])
        prev = word & 15
    return out


@pytest.mark.parametrize("bits", (2, 3))
def test_trellis_indexing(kernel, bits):
    tc = kernel.trellis
    book = tc.BOOKS[bits]
    assert len(book) == 16 << bits and np.isfinite(book).all()
    # Enumerate every two-symbol transition and seed. W3 rotates
    # only the even symbol to place history in the high four bits.
    states = torch.arange(16 << (2 * bits))
    q = torch.stack(
        [
            (states >> (bits * 3)) & ((1 << bits) - 1),
            (states >> (bits * 2)) & ((1 << bits) - 1),
            states & ((1 << bits) - 1),
            (states >> bits) & ((1 << bits) - 1),
        ],
        dim=-1,
    )
    pairs = tc._rotate(q, bits).view(-1, 2, 2)
    idx = (pairs[..., 1] << bits) + pairs[..., 0]
    address = (idx[:, 1] << 4) | (idx[:, 0] >> (2 * bits - 4))
    assert torch.equal(address.sort().values, states)
    expected = [_walk(row, bits, book)[-2:] for row in q.tolist()]
    assert tc.Expert((1, 16, 128), bits, 64, "cpu").bias[address].tolist() == expected
    z = torch.arange(5 * 128).reshape(5, 128)
    assert torch.equal(tc._rows(tc._lanes(z)), z)


def _oracle(x, bits, levels, scale, weight):
    # Enumerate all possible predecessor transitions, independent
    # of the device archive, traceback packing and lane order.
    n, length = x.shape
    size = 1 << bits
    states = np.arange(16 * size).reshape(size, 16)
    grid = np.asarray(levels, dtype=np.float32)[states]
    dist = np.full((n, 16), np.inf, dtype="float32")
    dist[:, 0] = 0
    paths = []
    for i in range(length):
        residual = x[:, i, None, None] - scale[:, i, None, None] * grid
        d = dist[:, states >> bits] + residual**2 * weight[:, i, None, None]
        paths.append(np.argmin(d, axis=1))
        dist = d.min(axis=1)
    chosen = dist.argmin(1)
    out = np.empty((n, length), dtype=np.int32)
    for i in reversed(range(length)):
        out[:, i] = chosen % size
        chosen = states[paths[i][np.arange(n), chosen], chosen] >> bits
    return out


@pytest.mark.parametrize("bits", (2, 3))
@pytest.mark.parametrize("group", (None, 64, 128))
def test_shortest_path(gb10, same, bits, group):
    tc = gb10.trellis
    book = tc._book(bits, "cuda")
    length = 32 if group else 128
    x = torch.randn(16, length, device="cuda")
    x[0] = 0
    x[1, ::2] = 3
    w = torch.rand_like(x) if group else torch.ones_like(x)
    w[2] = 0 if group else 1
    scale = torch.rand(x.numel() // (group or length), device="cuda").half()
    scale[0] = 0
    expanded = (
        tc._lanes(scale.repeat_interleave(group).reshape(-1, 128))
        if group
        else scale[:, None].expand_as(x)
    )
    ref = _oracle(
        x.cpu().numpy(),
        bits,
        book.tolist(),
        expanded.float().cpu().numpy(),
        w.cpu().numpy(),
    )
    lo, hi = tc.encode(x, scale, book, bits, w if group else None, group or 128)
    same(tc._unpack(lo, hi, bits).cpu(), torch.from_numpy(ref))


@pytest.mark.parametrize("bits", (2, 3))
@pytest.mark.parametrize("signed", (False, True))
def test_trellis_table(gb10, same, bits, signed):
    tc = gb10.trellis
    x = torch.randn(132, 128, device="cuda", dtype=torch.bfloat16)
    x[0] = 0
    x[3] = -0.5
    table = tc.Table(len(x), bits, x.device)
    table.fill(x[:64].cpu(), 0, signed_scales=signed)
    table.fill(x[64:], 64, signed_scales=signed)
    assert bool((table.scale < 0).any()) == signed
    with pytest.raises(ValueError):
        table.fill(x, 0, signed_scales=1)
    assert sum(t.nbytes for t in table.buffers()) == 132 * (16 * bits + 2) + (
        32 << bits
    )
    ids = torch.arange(len(x), device=x.device).reshape(3, -1).T
    ref = table.reference(ids)
    same(table(ids), ref)
    same(table(ids[:0]), ref[:0])
    same(table(ids[0, 0]), ref[0, 0])
    assert torch.count_nonzero(ref[0, 0]) == 0
    assert (
        torch.count_nonzero(table(torch.tensor([-1, len(x), 2**44], device=x.device)))
        == 0
    )
    with pytest.raises(ValueError):
        table.fill(x[:3], 0)
    with pytest.raises(ValueError):
        table(ids.int())
    assert tc.qualify_table(x.device, bits)


@pytest.mark.parametrize("bits", (2, 3))
@pytest.mark.parametrize("group", (64, 128))
@pytest.mark.parametrize("cyclic", (False, True))
def test_trellis_experts(gb10, same, bits, group, cyclic):
    tc = gb10.trellis
    w = torch.randn(7, 32, 256, dtype=torch.bfloat16, device="cuda") * 0.025
    w[0] = 0
    w[2] = 0.25
    prior = torch.rand(7, 256, device=w.device)
    prior[1, ::2] = 0
    p = tc.pack(w, bits, group, prior, cyclic=cyclic)
    assert p.nbytes == (
        w.numel() * bits // 8
        + w.numel() // group * 2
        + prior.numel() * 2
        + (64 << (2 * bits))
    )
    # Rescoring from the final, RMS-corrected scales would solve a
    # different path problem. Recover the paths selected *before* rescaling
    # and evaluate each symbol with an independent serial state machine.
    col = tc._columns(w, group, 3)
    same(p.column, col)
    src = w.float() / col[:, None].float()
    initial = src.view(-1, group).square().mean(-1).sqrt().half()
    book = tc._book(bits, w.device)
    lo, hi, best, ratio = tc._fit(
        w,
        col.float()[:, None],
        prior[:, None],
        group,
        initial,
        book,
        bits,
        cyclic=cyclic,
    )
    same(p.scale.flatten(), tc._balanced(best, ratio))
    levels = tc.BOOKS[bits]
    paths = tc._unpack(lo, hi, bits)
    walked = torch.tensor(
        [_walk(q, bits, levels, cyclic) for q in paths.tolist()],
        dtype=torch.float32,
        device=w.device,
    )
    values = tc._rows(walked)
    ref = (values.reshape(*p.scale.shape, group) * p.scale[..., None].float()).flatten(
        -2
    )
    ref = (ref * p.column[:, None].float()).bfloat16()
    assert torch.count_nonzero(ref[0]) == 0
    assert torch.isfinite(ref).all()
    ids = torch.tensor([5, 0, 5, 2], device=w.device)
    for frag in (False, True):
        if frag:
            gb10.fragments.transform(p)
        same(p.reference(), ref)
        same(p.reference(2, 5), ref[2:5])
        same(gb10.kernels.unpack(p), ref)
        same(gb10.kernels.unpack(p, ids), ref[ids])
        gb10.checks.qualify(
            w.device, bits, group, True, fragments=frag, trellis=True, cyclic=cyclic
        )
    same(p.cpu().reference(), ref.cpu())


@pytest.mark.parametrize("b,g", ((1, 64), (4, 64), (3, 32)))
def test_trellis_fail_closed(kernel, b, g):
    with pytest.raises(ValueError):
        kernel.trellis.Expert((1, 16, 128), b, g, "cpu")


@pytest.mark.parametrize("bits", (2, 3))
@pytest.mark.parametrize("group", (None, 64, 128))
def test_refitting_keeps_paths(kernel, monkeypatch, bits, group):
    tc = kernel.trellis

    def host(x, scale, book, b, weights=None, group=128, *, cyclic=False):
        assert not cyclic
        expanded = scale.repeat_interleave(group).view(-1, 128)
        expanded = tc._lanes(expanded) if weights is not None else expanded
        seq = _oracle(
            x.float().numpy(),
            b,
            book.tolist(),
            expanded.float().numpy(),
            weights.numpy()
            if weights is not None
            else np.ones(x.shape, dtype="float32"),
        )
        q = torch.from_numpy(seq).view(x.size(0), -1, 8)
        shift = torch.arange(8)
        lo = ((q & 3) << (2 * shift)).sum(-1).short()
        hi = (
            ((q >> 2) << shift).sum(-1).byte()
            if b == 3
            else x.new_empty(0, dtype=torch.uint8)
        )
        return lo, hi

    monkeypatch.setattr(tc, "encode", host)
    gen = torch.Generator().manual_seed(163)
    width = group or 128
    x = torch.randn(
        (2, 5, 256) if group else (8, 128), dtype=torch.bfloat16, generator=gen
    )
    x[0] = 0
    x[-1, ..., :32] *= 4
    book = tc._book(bits, "cpu")
    col = None
    prior = None
    if group:
        col = tc._columns(x, group, 3).float()[:, None]
        prior = torch.rand(len(x), 1, x.size(-1), generator=gen)
        prior[-1, :, :32] = 0
    initial = (
        (x.float() / col if group else x.float())
        .view(-1, width)
        .square()
        .mean(1)
        .sqrt()
        .half()
    )

    def run(steps):
        lo, hi, s, ratio = tc._fit(x, col, prior, width, initial, book, bits, steps)
        seq = tc._unpack(lo, hi, bits)
        raw = tc._decode(seq, book, bits)
        if group:
            raw = tc._rows(raw)
        reconstructed = (raw.reshape(-1, width) * s.float()[:, None]).reshape_as(x)
        delta = (
            ((reconstructed * col).bfloat16().float() - x) * prior
            if group
            else reconstructed.bfloat16().float() - x
        )
        assert torch.isfinite(ratio).all() and ratio[0] == 1
        assert ratio.min() >= 0.875 and ratio.max() <= 1.125
        adjusted = tc._balanced(s, ratio)
        old = s.view(len(ratio), -1)
        assert torch.equal(
            adjusted.view_as(old),
            (old.float() * ((1 + ratio.half().float()) / 2)[:, None]).half(),
        )
        return delta.view(-1, 128).square().sum(-1)

    # Before the explicitly separate norm correction, retaining the better
    # 128-element panel cannot degrade the measured BF16 residual.
    one = run(1)
    assert torch.all(run(2) <= one)

    # Independent selection over already decoded panels. Check that the
    # packed paths, including signs, come from a single candidate and that
    # ties on zero rows fall back to the old byte sequence.
    trial = tc._choose(x, col, prior, width, initial, book, bits, signed_scales=True)
    options = []
    losses = []
    for start in (1, -1, 1.5, -1.5) if group else (1, -1):
        scale = (initial.float() * abs(start)).half()
        lo, hi, s, ratio = tc._fit(
            -x if start < 0 else x, col, prior, width, scale, book, bits
        )
        final = tc._balanced(s, ratio)
        if start < 0:
            final = -final
        values = torch.tensor(
            [_walk(q, bits, tc.BOOKS[bits]) for q in tc._unpack(lo, hi, bits).tolist()]
        )
        if group:
            values = tc._rows(values)
        estimate = (values.reshape(-1, width) * final.float()[:, None]).reshape_as(x)
        if group:
            estimate = estimate * col
        delta = estimate.bfloat16().float() - x.float()
        if group:
            delta = delta * prior
        options.append((lo, hi, final))
        losses.append(delta.view(-1, 128).square().sum(1))
    costs = torch.stack(losses)
    best = costs.argmin(0)
    assert torch.equal(
        tc._panel_error(x, col, prior, width, book, bits, trial), costs.amin(0)
    )
    assert best[0] == 0
    for i, value in enumerate(trial):
        if i == 1 and bits == 2:
            assert value.numel() == 0
            continue
        candidates = torch.stack(
            [record[i].reshape(best.numel(), -1) for record in options]
        )
        expected = candidates[best, torch.arange(best.numel())].reshape_as(value)
        assert torch.equal(value.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("bits", (2, 3))
@pytest.mark.parametrize("group", (64, 128))
def test_signed_experts(gb10, same, bits, group):
    tc = gb10.trellis
    x = torch.randn(8, 32, 256, device="cuda", dtype=torch.bfloat16) / 64
    x[0] = 0
    x[3, :, ::27] *= 32
    prior = torch.rand(8, 256, device=x.device)
    prior[2] = 0
    with pytest.raises(ValueError):
        tc.pack(x, bits, group, prior, signed_scales=1)
    old = tc.pack(x, bits, group, prior)
    new = tc.pack(x, bits, group, prior, signed_scales=True)
    assert bool((new.scale < 0).any()) and bool((new.scale > 0).any())
    assert new.nbytes == old.nbytes
    same(old.column, new.column)
    same(old.bias, new.bias)
    for a, b in zip(old.buffers(), new.buffers(), strict=True):
        if a.shape[0] == 8:
            same(a[0], b[0])
            same(a[2], b[2])

    def cost(v):
        return ((v.float() - x.float()) * prior[:, None]).view(-1, 128).square().sum(-1)

    before = cost(old.reference())
    ref = new.reference()
    after = cost(ref)
    assert (before >= after).all() and (before > after).any()
    for frag in (False, True):
        if frag:
            gb10.fragments.transform(new)
        same(gb10.kernels.unpack(new), ref)
        same(new.reference(), ref)
        labels = torch.tensor([5, 1, 5, 0, 3], device=x.device)
        same(gb10.kernels.unpack(new, labels), ref[labels])
