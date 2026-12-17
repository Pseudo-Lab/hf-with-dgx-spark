"""Full-word descriptor equivalence and unchanged job coordinates."""

import importlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


def _module(kernel):
    return importlib.import_module(kernel.__name__ + ".reuse")


def _mode(count, position):
    i = position // 8 % 4
    if count == 1:
        return 1
    if count <= 16:
        return 2
    if count <= 19:
        return 4 + i
    if count <= 21:
        return 8 + i % 2
    if count <= 32:
        return 12 + i % 3
    if count <= 64:
        return 16 + i % 2
    if count <= 80:
        return 20 + i % 3
    return 24


def test_add_trees():
    # Exhaust every position at each change of the reduction formula.
    # For even / odd output tiles give the pair added first in FP32.
    def tree(count, p, j, k):
        if count == 1:
            return "single"
        if count <= 16:
            return "short"
        if count > (80 if k == 2048 else 32):
            return "long"
        i = p // 8
        if k == 2048 and 20 <= count <= 32:
            return "ab"
        if (k == 2048 and 33 <= count <= 64) or (k == 512 and count < 22):
            return "ab" if i % 2 == j else ("ac" if i % 2 else "bc")
        return ("ab", "ac", "bc", "ab")[i % 4]

    seen = {}
    for count in [*range(1, 130), 8192, 16385, 32768]:
        for p in range(count):
            pair = tuple(tree(count, p, j, k) for j in (0, 1) for k in (512, 2048))
            assert seen.setdefault(_mode(count, p), pair) == pair
    assert len(seen) == 16


def test_scope_isolation(kernel, monkeypatch):
    reuse = _module(kernel)
    api = kernel.front
    pg = importlib.import_module(kernel.__name__ + ".prefill_graph")
    monkeypatch.setattr(pg, "_validate_owner", lambda _: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    e = SimpleNamespace(up=object(), down=object(), act_fn=object())
    layer = SimpleNamespace(mlp=SimpleNamespace(experts=e))
    r = SimpleNamespace(
        _expert_rows=None,
        _prefill_graphs={13: object()},
        text=SimpleNamespace(layers=[layer] * 40),
    )
    with pytest.raises(RuntimeError), reuse.scope(r):
        pass
    r._prefill_graphs.clear()
    monkeypatch.setattr(reuse, "_supports", lambda *args: False)
    with pytest.raises(ValueError), reuse.scope(r):
        pass
    monkeypatch.setattr(reuse, "_supports", lambda *args: True)
    with pytest.raises(ZeroDivisionError), reuse.scope(r) as counts:
        session = r._expert_rows
        ids = torch.zeros(1, 13, dtype=torch.long)
        with pytest.raises(RuntimeError), reuse.scope(r):
            pass
        with api.active(object(), ids):
            for n, cache, checks in (
                (12, None, None),
                (32769, None, None),
                (13, object(), None),
                (13, None, []),
            ):
                with (
                    pytest.raises(ValueError),
                    session.prefill(torch.empty(1, n), cache, checks),
                ):
                    pass
            with (
                pytest.raises(ValueError),
                api.device_plan(),
                session.prefill(ids, None, None),
            ):
                pass
            with pytest.raises(RuntimeError), session.prefill(ids, None, None):
                api._ROW_CACHE.get().next.append(object())
            assert not counts and not session.bank and api._ROW_CACHE.get() is None
            session.bank.append(object())
            with session.prefill(ids, None, None):
                raise ZeroDivisionError
    assert (
        not counts
        and not session.bank
        and r._expert_rows is None
        and api._ROW_CACHE.get() is None
    )


def _binding(gb10):
    return gb10.front.qualify(torch.device("cuda", torch.cuda.current_device()))


@pytest.mark.parametrize("bad", [-(2**32), -1, 256, 2**32, 2**48 + 1])
def test_invalid_route(gb10, bad):
    ids = torch.zeros(13, 8, dtype=torch.int64, device="cuda")
    ids[-1, -1] = bad
    with pytest.raises(ValueError, match="expert index"):
        gb10.kernels.schedule(ids, checked=True)


@pytest.mark.parametrize("maximum", [False, True])
def test_tiles_and_words(gb10, same, maximum):
    reuse = _module(gb10)
    b = _binding(gb10)
    counts = [8192] * 8 if maximum else [*range(1, 85), 129, 257, 1023]
    if sum(counts) % 8:
        counts.append(8 - sum(counts) % 8)
    labels = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    ids = labels[torch.randperm(len(labels))].view(-1, 8).cuda()
    order, plan = gb10.kernels.schedule(ids, checked=True)
    n = len(ids)
    gates = torch.randint(-32768, 32768, (n, 8), device="cuda", dtype=torch.int16).view(
        torch.bfloat16
    )
    gates[1, 7] = 0.0
    x = torch.zeros(n, 2048, dtype=torch.bfloat16, device="cuda")
    s = reuse._stamps(b, ids, gates, order, plan)
    expected = [
        expert + (_mode(count, i) << 8)
        for expert, count in enumerate(counts)
        for i in range(count)
    ]
    expected = torch.tensor(expected, device="cuda", dtype=torch.int64)
    expected |= (gates.reshape(-1).view(torch.int16)[order].long() & 65535) << 32
    same(s.flatten()[order], expected)
    old = reuse._Record(x.clone(), s, x.clone())
    # The last input bit and a sign-only change must both invalidate the row.
    x[0, -1] = -0.0
    gates[1, 7] = -0.0
    x[2::131, 1509] = 2**-127
    x[-1, 0] = 1.0
    now = reuse._stamps(b, ids, gates, order, plan)
    selected, hits, nhit = reuse._filter(b, x, now, old, order, plan)
    eq = (x.view(torch.int16) == 0).all(1)
    eq[1] = False
    same(hits, eq)
    assert nhit == eq.sum().item()
    assert selected[2][6:] == plan[2][6:]
    dirty = (~eq[order // 8]).tolist()
    offsets = [0, *plan[0].tolist()]
    for k, width in enumerate((16, 16, 32, 32, 64, 64)):
        reference = []
        for code in plan[1][k][: plan[2][k]].tolist():
            expert = code & 255
            start = offsets[expert] + width * (code >> 8)
            if any(dirty[start : min(offsets[expert + 1], start + width)]):
                reference.append(code)
        assert sorted(selected[1][k][: selected[2][k]].tolist()) == sorted(reference)


@pytest.mark.parametrize("paired,vectorized", [(False, False), (True, True)])
@pytest.mark.parametrize("compact", [False, True])
def test_projection(gb10, paired, vectorized, same, compact):
    reuse = _module(gb10)
    exp = importlib.import_module(gb10.__name__ + ".exponent")
    api = gb10.front
    b = _binding(gb10)

    def values(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    def pack(m, k):
        return exp.Exponents(
            values(16, m, k) * 0.03125, b, paired=paired, vectorized=vectorized
        )

    up, down = pack(1024, 2048), pack(2048, 512)
    signatures = [(up, down, F.silu)]
    bank = []
    n = 512
    x = values(n + 13, 2048)
    ids = torch.arange(8, device="cuda").repeat(n + 13, 1)
    gates = values(n + 13, 8)
    for change, height in enumerate([n, n, n, n - 5, n + 13, n, n]):
        if change == 2:
            x[5, 119] *= -1.0
        if change == 5:
            ids[70:94, 1] = 11
        if change == 6:
            ids[:, 2] = 14
        with api.active(b, ids[:height, 0][None, :]):
            call = reuse._Call(signatures, bank, height, compact=compact)

            def run(height=height):
                return api.routed(
                    x[:height], ids[:height], gates[:height], up, down, F.silu
                )

            expected = run()
            token = api._ROW_CACHE.set(call)
            try:
                y = run()
            finally:
                api._ROW_CACHE.reset(token)
            same(y, expected)
            y.zero_()
        if not bank:
            bank = call.next
        elif change == 1:
            assert call.hits == n and call.kept == 0
        elif change == 6:
            assert call.hits == 0 and call.kept == call.jobs
        else:
            assert 0 < call.hits < height and 0 < call.kept < call.jobs


@pytest.mark.parametrize(
    "shape", [(8192, 8), (8193, 7), (32769, 8), (9000,), (1, 8193, 8)]
)
def test_extended_shape(kernel, shape):
    with pytest.raises(ValueError, match="8193"):
        kernel.kernels._extended_schedule(torch.empty(shape, dtype=torch.int64))


@pytest.mark.parametrize("bad", [-1, 256, 2**32, -(2**32), None])
def test_extended_labels(gb10, bad):
    ids = torch.arange(8, device="cuda").repeat(32768, 1)
    ids[-1, -1] = 0 if bad is None else bad
    with pytest.raises(ValueError):
        gb10.kernels._extended_schedule(ids)


def _unpack_job(job):
    assert (job >> 16) & 31 == 0 and job >> 22 == 0
    return job & 255, ((job >> 8) & 255) | ((job >> 13) & 256)


@pytest.mark.parametrize("n", [8193, 16384, 16385, 32767, 32768, 0])
def test_extended_schedule(gb10, n):
    if n:
        # Hit 512 tiles per expert and the last full work item.
        counts = [n] * 8
    else:
        # A ragged high-water mark, above the old 4096-entry plane.
        n = 32768
        counts = [1025] * 252 + [961] * 4
        assert sum(counts) == 8 * n
    labels = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    ids = labels[torch.randperm(len(labels))].reshape(n, 8).cuda()
    order, (ends, jobs, sizes, _, _) = gb10.kernels._extended_schedule(ids)
    assert ends[: len(counts)].tolist() == torch.tensor(counts).cumsum(0).tolist()
    expected = [
        (e, t) for e, count in enumerate(counts) for t in range((count + 63) // 64)
    ]
    assert sizes == [0] * 4 + [len(expected)] * 2 + [n * 8, max(counts)]
    if len(counts) == 256:
        assert len(expected) > 4096
    for k in (4, 5):
        assert [_unpack_job(j) for j in jobs[k][: sizes[k]].tolist()] == expected
    assert torch.equal(ids.flatten()[order], labels.cuda())


@pytest.mark.parametrize("n", [8193, 16385, 32768])
@pytest.mark.parametrize("k,m", [(2048, 1024), (512, 2048)])
def test_extended_mma(gb10, same, n, k, m):
    b = _binding(gb10)
    exp = importlib.import_module(gb10.__name__ + ".exponent")
    rows = n * 8

    def random(*sizes):
        return torch.randn(*sizes, device="cuda", dtype=torch.bfloat16)

    raw = random(8, m, k) * 0.03125
    packed = exp.Exponents(raw, b, paired=True, vectorized=True)
    ids = torch.arange(8, device="cuda").repeat(n, 1)
    x = random(rows, k)
    order, plan = gb10.kernels._extended_schedule(ids)
    ref = F.grouped_mm(x, raw.transpose(1, 2), offs=plan[0][:8])
    out = gb10.kernels.grouped(x, packed, plan)
    same(out, ref)
    if k != 512 or n != 32768:
        return
    # The mixed tile must keep its actual index above row 16384.
    reuse = _module(gb10)
    q = random(n, 2048)
    stamps = reuse._stamps(b, ids, random(n, 8), order, plan)
    old = reuse._Record(q.clone(), stamps, q)
    dirty = order[-1] // 8
    q[dirty, 0] = 1.0
    old.x[dirty, 0] = 0.0
    select, hits, count = reuse._filter(b, q, stamps, old, order, plan)
    assert count == n - 1 and select[2][4:6] == [8, 8]
    assert (7, 511) in {_unpack_job(v) for v in select[1][5][:8].tolist()}
    active = ~hits[order // 8]
    chosen = gb10.kernels.grouped(x, packed, select, clear=True)
    same(chosen[active], ref[active])


@pytest.mark.parametrize(
    "n", [13, 17, 32, 33, 64, 80, 81, 82, 4096, 8192, 8193, 16385, 32768]
)
def test_compacted_routes(gb10, same, n):
    reuse = _module(gb10)
    b = _binding(gb10)
    ids = torch.arange(8, device="cuda").repeat(n, 1)
    route = gb10.kernels._extended_schedule if n > 8192 else gb10.kernels.schedule
    order, plan = route(ids)
    gates = torch.zeros_like(ids, dtype=torch.bfloat16)
    x = torch.zeros(n, 2048, dtype=torch.bfloat16, device="cuda")
    stamps = reuse._stamps(b, ids, gates, order, plan)
    old = reuse._Record(x.clone(), stamps, x)
    x[-1, 2047] = -0.0
    hits, work = reuse._compare(b, x, stamps, old)
    assert work[6:8].tolist() == [1, n - 1]
    selected, reduced = reuse._compact(b, hits, order, stamps, plan, 1)
    if n <= 80:
        same(selected, order)
        same(reduced[0], plan[0])
        assert reduced[2] == plan[2]
    else:
        same(selected, torch.arange(8, device="cuda") + (n - 1) * 8)
        same(reduced[0][:8], torch.arange(1, 9, dtype=torch.int32, device="cuda"))
        assert reduced[2] == [0, 0, 0, 0, 8, 8, 8, 1]


@pytest.mark.parametrize("count", [1, 16, 17, 20, 22, 33, 65, 80, 81, 113, 512])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_compacted_mixed(gb10, same, count, delta):
    reuse = _module(gb10)
    b = _binding(gb10)
    n = 1024
    # Keep some very small runs live. The first group sees one cold
    # assignment at an arbitrary sorted position with a changed gate.
    ids = torch.arange(8, device="cuda").repeat(n, 1)
    ids[count:, 0] = 8
    ids[:33, 1] = 9
    ids[4:69, 2] = 10
    order, plan = gb10.kernels.schedule(ids, checked=True)
    gates = torch.ones_like(ids, dtype=torch.bfloat16)
    x = torch.zeros(n, 2048, dtype=torch.bfloat16, device="cuda")
    stamps = reuse._stamps(b, ids, gates, order, plan)
    old = reuse._Record(
        torch.zeros((n + delta, 2048), device=x.device, dtype=x.dtype), stamps, x
    )
    x[0, 1] = 1
    x[5::23, -3] = -0.0
    hits, work = reuse._compare(b, x, stamps, old)
    size = work[6].item()
    same(work[7 : 7 + size].sort().values.long(), torch.where(~hits)[0])
    selected, new = reuse._compact(b, hits, order, stamps, plan, size)
    live = ~hits[order // 8]
    start = 0
    for end in plan[0][:11].tolist():
        if end - start <= 80 and live[start:end].any():
            live[start:end] = True
        start = end
    same(selected, order[live])
    counts = torch.histc(ids.flatten()[selected].int(), bins=256, min=0, max=255)
    same(new[0], counts.cumsum(0, dtype=torch.int32))
    assert new[2][6] == len(selected)


@pytest.mark.parametrize(
    "n,m,changes,skip",
    [
        (8192, 8192, 0, False),
        (8192, 8192, 1, False),
        (8192, 8192, 32, False),
        (8192, 8192, 33, True),
        (8192, 8185, 0, False),
        (8192, 8127, 0, True),
        (512, 512, 1, True),
        (512, 512, 0, False),
    ],
)
def test_reject_only_prefix(kernel, n, m, changes, skip, monkeypatch):
    reuse = _module(kernel)
    api = kernel.front
    session = object.__new__(reuse._Session)
    session.compact = True
    session.ids = torch.zeros(1, n, dtype=torch.int64)
    session.bank = [None]
    session.counts = []
    session.experts = []
    session.size = 128
    ids = torch.zeros(1, m, dtype=torch.int64)
    if changes:
        ids[:, -changes:] = 1
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with api.active(object(), ids), session.prefill(ids, None, None):
        call = api._ROW_CACHE.get()
        assert (call is None) == skip
        if call is not None:
            call.layers = 40
    assert session.counts[-1].bypassed is skip


def test_device_check_dispatch_histogram():
    from device_check import _reuse_ids

    ids = _reuse_ids()
    assert ids.shape == (115, 8)
    assert ids.is_contiguous() and ids.dtype == torch.long
    assert all(len(set(row)) == 8 for row in ids.tolist())
    assert ids.flatten().bincount().tolist() == [
        1,
        16,
        17,
        22,
        32,
        33,
        64,
        65,
        80,
        81,
        109,
        100,
        100,
        100,
        100,
    ]
