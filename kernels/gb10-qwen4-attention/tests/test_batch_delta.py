"""Every intermediate attention result and every materialized FP32 slot."""

import pytest
import torch


def test_private_write_period(kernel):
    delta = kernel.batch_delta
    assert delta.plan(None) is None
    with kernel.rust_batch_state(period=3, warps=4) as outer:
        with kernel.rust_batch_state(period=1, warps=16) as inner:
            assert not inner and delta._config.get() == (1, 16, inner)
        assert delta._config.get() == (3, 4, outer)
    assert delta.plan(None) is None
    for p, w in ((True, 8), (2, 4.0), (5, 4), (0, 4), (1, 2), (1, 32)):
        with pytest.raises(ValueError), kernel.rust_batch_state(period=p, warps=w):
            pytest.fail("Invalid policy")


@pytest.mark.parametrize("warps", [4, 8, 16])
@pytest.mark.parametrize("n", [2, 5, 8])
@torch.inference_mode()
def test_graph_update(gb10, kernel, same, warps, n):
    dev = torch.device("cuda", torch.cuda.current_device())

    def bf(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=dev)

    mod = kernel.batch_delta
    coeff = kernel.decay._make(bf(32), bf(32))
    tables = kernel.tables.lookup(dev)
    s = torch.randn(n, 32, 128, 128, device=dev)
    hist = bf(n, 8192, 4)
    w = bf(8192, 1, 4)
    x = bf(n, 1, 8192)
    ab = bf(n, 2, 32)
    stream = torch.cuda.Stream()
    direct = kernel.window.independent
    with kernel.rust_batch_state(period=4, warps=warps) as counts:
        plan = mod.plan(dev)
        stripe = plan.bind(s)
        assert plan.nbytes == 4 + 3 * n * 32 * 260 * 4
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            direct(x, ab, w, hist, s, coeff, tables, pending=stripe)
        torch.cuda.current_stream().wait_stream(stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            result = direct(x, ab, w, hist, s, coeff, tables, pending=stripe)
    assert counts == {f"batch_delta{warps}": 1}
    # Include full cycles, short tails, exact zeros, and subnormals.
    for period in (1, 2, 3, 4):
        plan.period = period
        s.normal_()
        s[0].mul_(2.0**-119)
        s[-1].fill_(-0.0)
        hist.normal_()
        hist[0].mul_(2.0**-120)
        hist[-1].fill_(-0.0)
        full, previous = s.clone(), hist.clone()
        for run in (1, 2, 3, 4, 5):
            for j in range(run):
                x.normal_()
                x[0].mul_(2.0**-119)
                x[-1].fill_(-0.0)
                ab.normal_()
                ab[0, 0, :4] = torch.tensor([-100.0, 0.0, 1.0, 30.0], device=dev)
                baseline = s.clone()
                wanted = direct(x, ab, w, previous, full, coeff, tables)
                result.view(torch.int16).fill_(-1)
                plan.replay(g)
                same(result, wanted)
                same(hist, previous)
                if (j + 1) % period:
                    same(s, baseline)
                else:
                    same(s, full)
            plan.finish()
            plan.finish()
            same(s, full)
            assert plan.depth == 0 and plan.command.item() == 4
            # A fresh slot must not inherit any work from the preceding one.
            s[0].normal_()
            full[0].copy_(s[0])
            stripe.records.fill_(float("nan"))
    with pytest.raises(ValueError):
        stripe.launch(x, ab, s.clone(), result, coeff, tables[1])
    with pytest.raises(ValueError):
        stripe.launch(x, ab, s, result, (coeff[0], coeff[1].clone()), tables[1])
    with pytest.raises(ValueError):
        plan.bind(s[:1])
    with pytest.raises(ValueError):
        plan.bind(s.transpose(-1, -2))


@pytest.mark.parametrize("period,n", [(5, 2), (8, 8), (9, 2), (16, 8)])
@torch.inference_mode()
def test_extended_replay(gb10, kernel, same, period, n):
    dev = torch.device("cuda", torch.cuda.current_device())

    def bf(*shape):
        return torch.randn(shape, device=dev, dtype=torch.bfloat16)

    x = bf(n, 1, 8192)
    ab = bf(n, 2, 32)
    y = bf(n, 32, 128)
    expected = torch.empty_like(y)
    s = torch.randn(n, 32, 128, 128, device=dev)
    coeff = kernel.decay._make(bf(32), bf(32))
    sigmoid = kernel.tables.lookup(dev)[1]
    stream = torch.cuda.Stream()
    limit = 8 if period <= 8 else 16
    with kernel.rust_batch_state(period=period, warps=16) as ledger:
        plan = kernel.batch_delta.plan(dev)
        stripe = plan.bind(s)
        assert plan.limit == limit and plan.nbytes == 4 + (limit - 1) * n * 32 * 260 * 4
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            stripe.launch(x, ab, s, y, coeff, sigmoid)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                stripe.launch(x, ab, s, y, coeff, sigmoid)
        torch.cuda.current_stream().wait_stream(stream)
        assert ledger == {f"batch_delta16_l{limit}": 1}
    for tail in range(period):
        s.normal_()
        s[0, 0].mul_(2.0**-119)
        s[-1, -1].fill_(-0.0)
        ref = s.clone()
        stripe.records.fill_(float("nan"))
        for i in range(period + tail):
            x.normal_()
            x[-1].fill_(-0.0)
            ab.normal_()
            ab[0, 0, :4] = torch.tensor([-100.0, 0.0, 1.0, 30.0], device=dev)
            old = s.clone()
            kernel.window._batch_advance[(256, n)](
                x,
                ab,
                ref,
                expected,
                *coeff,
                sigmoid,
                num_warps=1,
                enable_fp_fusion=False,
            )
            plan.replay(graph)
            same(y, expected)
            same(s, old if (i + 1) % period else ref)
        assert plan.depth == tail
        plan.finish()
        plan.finish()
        same(s, ref)
        assert plan.depth == 0 and plan.mode == limit and plan.command.item() == limit


def test_extended_bounds(kernel):
    for p, w in ((17, 16), (9, 8), (6, 4), (8, 16.0)):
        with pytest.raises(ValueError), kernel.rust_batch_state(period=p, warps=w):
            pytest.fail("Unsupported shape")
    for p in range(5, 17):
        with kernel.rust_batch_state(period=p, warps=16):
            assert kernel.batch_delta._config.get()[:2] == (p, 16)
