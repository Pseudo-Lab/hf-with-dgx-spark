"""Guard flat scan writes and replay new length maps on the same addresses."""

import torch
from test_prefill_rows import modules, same


def test_guarded_output(gb10):
    chunk, dev, _, short, _, _ = modules(gb10)
    sizes = (33, 64, 65, 128)
    n = sum(sizes)
    plan = chunk.plan_rows(sizes, dev, quartet=True)
    m = short.membership
    fn = m._loaded(dev)["delta_scan_flat"]
    count = plan.count
    # Each zero-filled plane is in the same physical shape as the
    # fused preparer's FP32 tiles. Use a bit-pattern canary outside.
    total = count * 32
    q = torch.zeros((total, 8192), device=dev)
    intra = torch.zeros((total, 4096), device=dev)
    decay = torch.ones(total, device=dev)
    result = torch.empty(n + 2, 32, 128, device=dev, dtype=torch.bfloat16)
    state = torch.empty(4, 32, 128, 128, device=dev)

    def emit(inputs, control):
        result.view(torch.int16).fill_(0x3456)
        state.fill_(7.0)
        m._launch(
            fn,
            128,
            128,
            q,
            q,
            q,
            q,
            intra,
            decay,
            inputs,
            state,
            result[1:-1],
            rows=4,
            control=control,
        )
        assert (result[[0, -1]].view(torch.int16) == 0x3456).all()

    control = (n << 32) | count
    emit(plan.span, control)
    assert (
        not result[1:-1].view(torch.int16).any() and not state.view(torch.int32).any()
    )

    # Invalid triples must return before reading a plane or writing own state.
    for field, bad in ((0, -1), (0, n - 32), (1, 32), (1, 129), (2, count), (2, -1)):
        span = plan.span.clone()
        span[field] = bad
        emit(span, control)
        assert (result[1:34].view(torch.int16) == 0x3456).all() and (
            state[0] == 7
        ).all()
        assert (
            not result[34:-1].view(torch.int16).any()
            and not state[1:].view(torch.int32).any()
        )
    for wrong in ((n << 32) | 33, ((64 * count + 1) << 32) | count):
        emit(plan.span, wrong)
        assert (result.view(torch.int16) == 0x3456).all() and (state == 7).all()


def test_changed_boundaries(gb10):
    chunk, dev, _, short, _, _ = modules(gb10)
    sizes = (33, 64, 65, 128, 57, 94, 83, 63)
    layout = chunk.plan_rows(sizes, dev)
    span = layout.span
    count = layout.count
    n = sum(sizes)
    rng = torch.Generator(device=dev).manual_seed(871)

    def fresh(*shape):
        return torch.randn(shape, device=dev, dtype=torch.bfloat16, generator=rng)

    t = fresh(count, 64, 8192)
    g = -torch.rand(1, n, 32, device=dev, generator=rng) * 0.1
    beta = fresh(1, n, 32).sigmoid()

    def compute():
        cum, scale = short.rates_rows(g, beta, span, count)
        return short.dispatch_rows(t, cum, scale, span, skip_zero=True, tokens=n)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            compute()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual, last = compute()
        for lengths in (sizes, sizes[::-1], sizes[2:] + sizes[:2]):
            new = chunk.plan_rows(lengths, dev)
            span.copy_(new.span)
            t.zero_()
            for start, k in zip(new.starts, lengths, strict=True):
                t.flatten(0, 1)[start : start + k].copy_(fresh(k, 8192))
            cum, scale = short.rates_rows(g, beta, span, count)
            ref, state = short.dispatch_rows(t, cum, scale, span)
            gold = torch.cat(
                [
                    ref.flatten(0, 1)[i : i + k]
                    for i, k in zip(new.starts, lengths, strict=True)
                ]
            )
            actual.fill_(float("nan"))
            last.fill_(float("nan"))
            graph.replay()
            same(actual[0], gold)
            same(last, state)
    torch.cuda.current_stream().wait_stream(stream)
