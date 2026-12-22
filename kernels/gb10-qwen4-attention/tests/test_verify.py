"""All accepted prefixes must preserve the FP32 recurrent state exactly."""

import pytest
import torch


def test_scoped_verification(kernel):
    with pytest.raises(TypeError), kernel.rust_window(1):
        pass
    assert kernel.verify._plan.get() is None
    with kernel.rust_window() as calls:
        with kernel.rust_window(False) as inner:
            assert kernel.verify._plan.get() is None and not inner
        assert kernel.verify._plan.get() is calls
    assert kernel.verify._plan.get() is None


def _case(kernel, n):
    device = torch.device("cuda", torch.cuda.current_device())

    def bf(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16)

    args = (
        bf(n, 1, 8192),
        bf(n, 2, 32),
        bf(8192, 1, 4),
        bf(1, 8192, 4),
        torch.randn(1, 32, 128, 128, device=device),
        kernel.decay._make(bf(32), bf(32)),
        kernel.tables.lookup(device),
    )
    return args


@pytest.mark.parametrize("n", [*range(1, 9), 16])
@torch.inference_mode()
def test_exact_records(gb10, kernel, same, n):
    x, ab, w, history, state, coeff, tables = _case(kernel, n)
    seed = state.clone()
    assert coeff[0].shape == (13056, 32)
    assert coeff[1].dtype == torch.int32
    for mode in ("mixed", "tiny", "cancel"):
        if mode == "tiny":
            state.mul_(2.0**-120)
            history.mul_(2.0**-120)
            x.mul_(2.0**-120)
        elif mode == "cancel":
            state.copy_(seed)
            x.zero_()
            history[..., ::2] = -0.0
            x[..., 2048:4096] = -0.0
        start = state.clone()
        c = history.clone()
        a = kernel.window.advance(x, ab, w, c, state, coeff, tables, defer=True)
        d = history.clone()
        with kernel.rust_window() as calls:
            b = kernel.window.advance(x, ab, w, d, state, coeff, tables, defer=True)
        expected = {} if n < 3 else {"verify8" if n <= 8 else "verify16": 1}
        assert calls == expected
        same(a[0], b[0])
        same(a[1], b[1])
        same(a[2][..., :257], b[2][..., :257])
        same(c, d)
        same(start, state)
        for take in range(1, n + 1):
            i = state.clone()
            j = state.clone()
            kernel.window.commit(i, a[2], take)
            kernel.window.commit(j, b[2], take)
            same(i, j)


@torch.inference_mode()
def test_private_table_identity(gb10, kernel, same):
    x, ab, w, c, s, (table, keys), tables = _case(kernel, 8)
    with kernel.rust_window() as calls:
        got = kernel.window.advance(
            x, ab, w, c.clone(), s, (table, keys.clone()), tables, defer=True
        )
        assert not calls
        kernel.window.advance(
            x, ab, w, c.clone(), s.clone(), (table, keys), tables, defer=False
        )
        assert not calls
        ref = kernel.window.advance(
            x, ab, w, c.clone(), s, (table, keys), tables, defer=True
        )
        assert calls == {"verify8": 1}
    same(got[0], ref[0])
    same(got[2][..., :257], ref[2][..., :257])


@pytest.mark.parametrize("n", [5, 8, 16])
@torch.inference_mode()
def test_replay_reads_new_values(gb10, kernel, same, n):
    x, ab, w, c, s, coeff, tables = _case(kernel, n)

    def launch():
        return kernel.window.advance(x, ab, w, c, s, coeff, tables, defer=True)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), kernel.rust_window() as calls:
        launch()
        with torch.cuda.graph(graph, stream=stream):
            got = launch()
        assert calls == {"verify8" if n <= 8 else "verify16": 2}
    torch.cuda.current_stream().wait_stream(stream)
    for i in range(2):
        x.normal_()
        ab.normal_()
        s.normal_()
        c.normal_()
        prior = c.clone()
        for y in got:
            y.fill_(float("nan"))
        graph.replay()
        ref = kernel.window.advance(x, ab, w, prior, s, coeff, tables, defer=True)
        same(prior, c)
        same(ref[0], got[0])
        same(ref[1], got[1])
        same(ref[2][..., :257], got[2][..., :257])


@pytest.mark.parametrize("n", [4, 8])
@pytest.mark.parametrize("limit", [8, 12, 16])
@torch.inference_mode()
def test_deferred_rollover(gb10, kernel, same, n, limit):
    # Replay a single graph while changing both the acceptance length and
    # which physical bank contains the live prefix. Compare every boundary,
    # including the first lane to end before the other lanes finish.
    x, ab, w, h, state, coeff, tables = _case(kernel, n)
    state[:, :, 0, :] = -0.0
    h[:, :, :1] = -0.0
    ref_state, ref_h = state.clone(), h.clone()
    buf = kernel.verify._Pending((state,), n, limit)
    graph = torch.cuda.CUDAGraph()

    def step():
        return kernel.window.advance(
            x, ab, w, h, state, coeff, tables, defer=True, _buffer=buf
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), kernel.rust_window() as calls:
        step()
        h.copy_(ref_h)
        with torch.cuda.graph(graph, stream=stream):
            y, history, records = step()
    torch.cuda.current_stream().wait_stream(stream)
    assert calls == {f"defer{n}": 2}
    assert records is None
    rolled = 0
    # Force both bank transitions even at n=4 and the 16-record limit.
    for i, take in enumerate([*range(1, n + 1), n, n, 1, n, 2, n, n, n]):
        x.normal_()
        ab.normal_()
        x[:, :, :128] = -0.0
        if i == n:
            x.mul_(2.0**-100)
        if i == n + 1:
            x.zero_()
        expected, copies, factors = kernel.window.advance(
            x, ab, w, ref_h, ref_state, coeff, tables, defer=True
        )
        old = buf.bank
        before = state.clone()
        graph.replay()
        buf.accept(take)
        same(y, expected)
        same(h, ref_h)
        same(history, copies)
        if old != buf.bank:
            same(state, ref_state)
            rolled += 1
        else:
            same(state, before)
        planes = buf.buffers[state.data_ptr()][1][buf.bank]
        offset = buf.used - take
        same(planes[offset : offset + n, :, :257], factors[:, :, :257])
        if take < n:
            h.copy_(history[take - 1].view_as(h))
            ref_h.copy_(copies[take - 1].view_as(ref_h))
        kernel.window.commit(ref_state, factors, take)
        candidate = state.clone()
        kernel.window.commit(candidate, planes, buf.used)
        same(candidate, ref_state)
    assert rolled >= 2
    buf.finish()
    same(state, ref_state)
    assert buf.used == buf.bank == buf.command.item() == 0
    buf.finish()
    same(state, ref_state)


@torch.inference_mode()
def test_deferred_guards(gb10, kernel):
    x, ab, w, h, state, coeff, tables = _case(kernel, 4)
    cls = kernel.verify._Pending
    for states, n, limit in [
        ([], 4, 8),
        ([state, state], 8, 8),
        ([state], 3, 8),
        ([state], 4, 9),
        ([state], 4, True),
    ]:
        with pytest.raises(ValueError):
            cls(states, n, limit)
    buf = cls((state,), 4, 8)
    for take in (-1, 0, True, 5):
        with pytest.raises(ValueError):
            buf.accept(take)
    with kernel.rust_window(), pytest.raises(ValueError):
        kernel.window.advance(
            x, ab, w, h, state.clone(), coeff, tables, defer=True, _buffer=buf
        )
    with kernel.rust_window(False), pytest.raises(RuntimeError):
        kernel.window.advance(
            x, ab, w, h, state, coeff, tables, defer=True, _buffer=buf
        )


@pytest.mark.parametrize("limit", [8, 12, 16])
@torch.inference_mode()
def test_mixed_deferred(gb10, kernel, same, limit):
    x, ab, w, h, state, coeff, tables = _case(kernel, 16)
    buf = kernel.verify._Flexible((state,), limit)
    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    widths = (2, 3, 4, 5, 6, 7, 8, 16)
    with torch.cuda.stream(stream), kernel.rust_window() as calls:
        for n in widths:
            graph = torch.cuda.CUDAGraph()

            def launch(n=n):
                return kernel.window.advance(
                    x[:n], ab[:n], w, h, state, coeff, tables, defer=True, _buffer=buf
                )

            launch()
            with torch.cuda.graph(graph, stream=stream):
                out, history, records = launch()
            assert records is None
            graphs[n] = (graph, out, history)
        assert calls == {"defer_flex": 2 * len(widths)}
    torch.cuda.current_stream().wait_stream(stream)

    state[:, 2].fill_(-0.0)
    state[:, 4].mul_(2.0**-118)
    ref = state.clone()
    hist = h.clone()
    pair = buf.buffers[state.data_ptr()][1]
    rolled = 0
    for i, (n, k) in enumerate(
        [
            (8, 3),
            (2, 2),
            (7, 6),
            (16, 15),
            (3, 1),
            (6, 4),
            (5, 2),
            (4, 3),
            (2, 1),
            (8, 8),
            (16, 16),
            (2, 1),
            (5, 5),
        ]
    ):
        x.normal_()
        ab.normal_()
        if i % 3 == 0:
            x[:, :, :128] = -0.0
        if i == 8:
            x.mul_(2**-115)
        y, saved, records = kernel.window.advance(
            x[:n], ab[:n], w, hist, ref, coeff, tables, defer=True
        )
        graph, out, history = graphs[n]
        out.fill_(float("nan"))
        history.fill_(float("nan"))
        buf.begin(n)
        rolled += buf.roll
        graph.replay()
        same(out, y)
        same(history, saved)
        same(h, hist)
        buf.accept(k)
        if k < n:
            h.copy_(history[k - 1].view_as(h))
            hist.copy_(saved[k - 1].view_as(hist))
        kernel.window.commit(ref, records, k)
        assert 1 <= buf.used <= 16
        # Neither rejected candidates nor data from the opposite bank
        # are valid after commit. Poison them before the next replay.
        pair[buf.bank, buf.used :].fill_(float("nan"))
        pair[buf.bank ^ 1].fill_(float("nan"))
        live = state.clone()
        kernel.window.commit(live, pair[buf.bank], buf.used)
        same(live, ref)
    assert rolled >= 4
    buf.finish()
    same(state, ref)
    assert buf.used == buf.width == buf.bank == buf.command.item() == 0


@torch.inference_mode()
def test_mixed_guard(gb10, kernel):
    state = _case(kernel, 8)[4]
    buf = kernel.verify._Flexible((state,), 12)
    for n in (1, 9, 15, 17, True, 2.0):
        with pytest.raises(ValueError):
            buf.begin(n)
    with pytest.raises(ValueError):
        buf.accept(1)
    buf.begin(3)
    with pytest.raises(RuntimeError):
        buf.begin(2)
    with pytest.raises(RuntimeError):
        buf.finish()
    for take in (4, 0, -1, True):
        with pytest.raises(ValueError):
            buf.accept(take)
    buf.reset()
    assert buf.width == buf.used == buf.command.item() == 0


@torch.inference_mode()
@pytest.mark.parametrize("mode", ["mixed", "tiny", "zero"])
def test_carry16(gb10, kernel, same, mode):
    x, ab, w, history, state, coeff, tables = _case(kernel, 16)
    if mode == "tiny":
        state.mul_(2.0**-120)
        x.mul_(2.0**-120)
        history.mul_(2.0**-120)
    if mode == "zero":
        state[..., ::2] = -0.0
        state[..., 1::2] = 0.0
        x.zero_()
        history[..., ::2] = -0.0
        history[..., 1::2] = 0.0
    seed = state.clone()
    before = history.clone()
    after = history.clone()
    with kernel.rust_window(False):
        values, undo, records = kernel.window.advance(
            x, ab, w, before, state, coeff, tables, defer=True
        )
    with kernel.rust_window() as calls:
        y, copies, ops, checkpoint = kernel.window.advance(
            x, ab, w, after, state, coeff, tables, defer=True, _carry=True
        )
    assert calls == {"carry16": 1}
    assert checkpoint.data_ptr() != state.data_ptr()
    same(values, y)
    same(undo, copies)
    same(records[..., :257], ops[..., :257])
    same(before, after)
    same(state, seed)
    for i in range(1, 17):
        reference = seed.clone()
        actual = seed.clone()
        kernel.window.commit(reference, records, i)
        kernel.window.commit(actual, ops, i)
        same(actual, reference)
    same(checkpoint, reference)
    same(state, seed)


@torch.inference_mode()
def test_carry_errors_before_mutation(gb10, kernel, same):
    x, ab, w, history, state, coeff, tables = _case(kernel, 16)
    seed = state.clone()
    prior = history.clone()
    args = (x, ab, w, history, state, coeff, tables)
    with kernel.rust_window(False), pytest.raises(RuntimeError, match="rust_window"):
        kernel.window.advance(*args, defer=True, _carry=True)
    with kernel.rust_window():
        with pytest.raises(ValueError, match="16 unbuffered"):
            kernel.window.advance(*args, defer=True, _carry=True, _buffer=object())
        with pytest.raises(ValueError, match="16 unbuffered"):
            kernel.window.advance(x[:8], ab[:8], *args[2:], defer=True, _carry=True)
        with pytest.raises(ValueError, match="16 unbuffered"):
            kernel.window.advance(*args, defer=True, _carry=1)
        with pytest.raises(RuntimeError, match="checkpoint"):
            kernel.window.advance(
                *args[:5], (coeff[0], coeff[1].clone()), tables, defer=True, _carry=True
            )
    same(seed, state)
    same(prior, history)


def _leaves(kernel, same, n, stem, *, graph=False):
    x, ab, w, history, state, coeff, tables = _case(kernel, n)
    start = state.clone()
    cache = history.clone()
    # Exercise subnormals, a signed zero key and normal rows in one batch.
    x[:, 0, :128].mul_(2**-120)
    x[stem, 0, 2048:2176] = -0.0
    cache[:, ::127, :] = -0.0
    history.copy_(cache)

    def run():
        return kernel.window.advance(
            x, ab, w, history, state, coeff, tables, defer=True, _stem=stem
        )

    with kernel.rust_window() as calls:
        y, copies, records = run()
        assert calls == {"verify_leaves": 1}
        if graph:
            h = torch.cuda.CUDAGraph()
            history.copy_(cache)
            with torch.cuda.graph(h):
                y, copies, records = run()
            assert calls == {"verify_leaves": 2}
            x[stem].neg_()
            x[-1].fill_(0)
            history.copy_(cache)
            y.fill_(torch.nan)
            records.fill_(torch.nan)
            h.replay()
    same(state, start)
    all_copies = torch.cat((copies, history))
    for end in range(stem, n):

        def path(t, end=end):
            return torch.cat((t[:stem], t[end : end + 1]))

        ref_cache = cache.clone()
        expected, past, witness = kernel.window.advance(
            path(x), path(ab), w, ref_cache, start, coeff, tables, defer=True
        )
        same(start, state)
        same(path(y), expected)
        same(path(records[..., :257]), witness[..., :257])
        same(path(all_copies), torch.cat((past, ref_cache)))
        for take in range(1, stem + 2):
            got = state.clone()
            gold = start.clone()
            kernel.window.commit(
                got, records, take, _last=end if take == stem + 1 else None
            )
            kernel.window.commit(gold, witness, take)
            same(got, gold)


@pytest.mark.parametrize("n", range(3, 9))
@torch.inference_mode()
def test_sibling_paths(gb10, kernel, same, n):
    for stem in range(1, n - 1):
        _leaves(kernel, same, n, stem)


@torch.inference_mode()
def test_replay_leaves(gb10, kernel, same):
    _leaves(kernel, same, 8, 2, graph=True)


@torch.inference_mode()
def test_reject_leaf_errors(gb10, kernel):
    args = _case(kernel, 4)
    records = args[4].new_empty((4, 32, 260))
    for bad in (0, -1, 4, True, 2.0):
        with pytest.raises(ValueError):
            kernel.window.commit(args[4], records, 3, _last=bad)
    for bad in (-1, True, 3, 4, 1.0):
        with pytest.raises(ValueError):
            kernel.window.advance(*args, defer=True, _stem=bad)
    with pytest.raises(ValueError):
        kernel.window.advance(*args, defer=False, _stem=1)
    with pytest.raises(RuntimeError):
        kernel.window.advance(*args, defer=True, _stem=1)
    with kernel.rust_window(), pytest.raises(RuntimeError):
        kernel.window.advance(
            *args[:5],
            (args[5][0], args[5][1].clone()),
            args[6],
            defer=True,
            _stem=1,
        )


@pytest.mark.parametrize("limit", [8, 12, 16])
@torch.inference_mode()
def test_buffered_leaves(gb10, kernel, same, limit):
    x, ab, w, h, state, coeff, tables = _case(kernel, 16)
    state[:, 1].fill_(-0.0)
    state[:, 2].mul_(2.0**-116)
    buf = kernel.verify._Flexible((state,), limit)
    banks = buf.buffers[state.data_ptr()][1]
    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), kernel.rust_window() as calls:
        for n in range(3, 9):

            def launch(n=n):
                return kernel.window.advance(
                    x[:n],
                    ab[:n],
                    w,
                    h,
                    state,
                    coeff,
                    tables,
                    defer=True,
                    _stem=n - 2,
                    _buffer=buf,
                )

            launch()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out, undo, records = launch()
            assert records is None
            graphs[n] = graph, out, undo
        assert calls == {"defer_leaves": 12}
    torch.cuda.current_stream().wait_stream(stream)
    expected = state.clone()
    rolled = 0
    for take in range(1, 9):
        for n in range(max(take, 3), 9):
            stem = n - 2
            x.normal_()
            ab.normal_()
            x[:stem, 0, :128].mul_(2**-115)
            x[stem, 0, 2048:2176] = -0.0
            h[:, ::103, :] = -0.0
            before = h.clone()
            g, out, undo = graphs[n]
            out.fill_(torch.nan)
            undo.fill_(torch.nan)
            buf.begin(n)
            rolled += int(buf.roll)
            g.replay()
            bank = buf.bank ^ int(buf.roll)
            start = 0 if buf.roll else buf.used
            rec = banks[bank, start : start + n]
            histories = torch.cat((undo, h))
            choice = stem + int(take == n)
            for end in (stem, stem + 1):

                def path(t, end=end, stem=stem):
                    return torch.cat((t[:stem], t[end : end + 1]))

                past = before.clone()
                y, copies, record = kernel.window.advance(
                    path(x), path(ab), w, past, expected, coeff, tables, defer=True
                )
                same(y, path(out))
                same(torch.cat((copies, past)), path(histories))
                same(record[..., :257], path(rec)[..., :257])
                if end == choice:
                    accepted = record
            logical = min(take, stem + 1)
            buf.accept_leaf(take, stem)
            if take < n:
                h.copy_(undo[take - 1].view_as(h))
            same(h, histories[take - 1 : take])
            kernel.window.commit(expected, accepted, logical)
            assert buf.used == start + logical and buf.bank == bank and not buf.width
            banks[bank, buf.used :].fill_(torch.nan)
            banks[bank ^ 1].fill_(torch.nan)
            materialized = state.clone()
            kernel.window.commit(materialized, banks[bank], buf.used)
            same(materialized, expected)
    assert rolled >= 5
    buf.finish()
    same(state, expected)
    assert buf.command.item() == buf.bank == buf.used == buf.width == 0


@torch.inference_mode()
def test_buffered_leaves_guards(gb10, kernel, same):
    args = _case(kernel, 4)
    state = args[4]
    buf = kernel.verify._Flexible((state, state.clone(), state.clone()), 12)
    with pytest.raises(ValueError):
        buf.accept_leaf(2, 2)
    buf.begin(4)
    for bad in ((0, 2), (5, 2), (1, 0), (1, True), (True, 2), (2.0, 2), (1, 3)):
        with pytest.raises(ValueError):
            buf.accept_leaf(*bad)
    before = args[3].clone()
    for invalid, stem in ((buf, 1), (kernel.verify._Pending((state,), 4, 12), 2)):
        with pytest.raises(ValueError):
            kernel.window.advance(*args, defer=True, _buffer=invalid, _stem=stem)
    same(before, args[3])
    for j, (_, banks) in enumerate(buf.buffers.values()):
        banks[0, 2].fill_(torch.nan)
        banks[0, 3].fill_(j + 1.0)
    buf.accept_leaf(4, 2)
    for j, (_, banks) in enumerate(buf.buffers.values()):
        same(banks[0, 2], torch.full_like(banks[0, 2], j + 1.0))
    assert buf.used == 3
