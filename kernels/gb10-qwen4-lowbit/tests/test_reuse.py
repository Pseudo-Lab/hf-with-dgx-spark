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
    for count in [*range(1, 130), 8192]:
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
                (8193, None, None),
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
def test_projection(gb10, paired, vectorized, same):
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
            call = reuse._Call(signatures, bank, height)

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
