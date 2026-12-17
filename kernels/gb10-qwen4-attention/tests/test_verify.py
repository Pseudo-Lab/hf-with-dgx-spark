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
