"""Check every active-group count, the masked safety path and inactive tails."""

import pytest
import torch


def test_dispatch(kernel):
    suffix = kernel.suffix
    for cap, wanted in ((4096, 0), (8192, 0), (16384, 4), (32768, 2)):
        assert suffix._gather_width(cap, True) == wanted
        assert suffix._gather_width(cap, False) == 0
        with suffix.observe(previous=True):
            assert suffix._gather_width(cap, True) == 0
        assert suffix._gather_width(cap, True) == wanted


@pytest.mark.parametrize("cap,w", [(16384, 4), (32768, 2)])
@torch.inference_mode()
def test_compact_scores(kernel, gb10, same, cap, w):
    device = torch.device("cuda", torch.cuda.current_device())
    mod = kernel.suffix.membership
    f = mod._loaded(device)
    data = {"device": device, "dtype": torch.bfloat16}
    d = 3
    q = torch.randn(d, 1, 16, 256, **data)
    k = torch.randn(1, 2, cap, 256, **data)
    v = torch.zeros_like(k)
    physical = torch.empty_like(k)
    rows = cap // 128
    # 33 successive tiles contain 0..32 groups. A coprime permutation
    # prevents one contiguous span from being enough to pass the test.
    t = torch.arange(rows, device=device)[None, :, None]
    j = torch.arange(d, device=device)[:, None, None]
    i = torch.arange(32, device=device)[None, None, :]
    groups = (i * 13 + j * 5) % 32 < (t + j * 7) % 33
    assert set(groups[0].sum(1).tolist()) == set(range(33))
    selected = groups.repeat_interleave(4, 2).reshape(d, cap)
    bad = torch.empty(cap, device=device, dtype=torch.bool)
    pos = torch.arange(d, device=device)

    def scores(width):
        x = torch.full((d, 16, cap), 123.0, device=device)
        peaks = torch.full((d, 16, rows), -0.25, device=device)
        mod._launch(
            f["query_gather" + str(width) if width else "query_striped"],
            d if width else rows,
            width * 32 if width else 128,
            q,
            physical,
            selected,
            read,
            pos,
            x,
            peaks,
            rows=2,
            planes=rows if width else d,
        )
        return x, peaks

    for case, last in enumerate((cap - 1, cap - 2, 128, 129, 130)):
        pos.copy_(torch.arange(last - d + 1, last + 1, device=device))
        if case == 1:
            # The top-k mask alone would omit the two exceptional rows.
            k[0, 1, 3, 11] = torch.nan
            v[0, 0, 5, 7] = torch.inf
            q[1, 0, 2, 11] = -torch.inf
            q[2, 0, 6, 38] = float("nan")
            k[:, :, -1, :].fill_(float("nan"))
        if case >= 2:
            q.normal_()
            k.normal_()
            v.zero_()
            selected.random_(0, 2)
            k[:, :, last + 1 :] = float("nan")
        kernel.watch.mark(k, v, bad, None, cap)
        read = kernel.watch.choose(q, bad, selected, pos, False)
        if case == 1:
            assert not selected[0, 3] and not selected[0, 5]
            assert read[0, 3] and read[0, 5]
        kernel.watch._write(physical, k)
        for before, after in zip(scores(0), scores(w), strict=True):
            same(before, after)


@pytest.mark.parametrize("cap,w", [(16384, 4), (32768, 2)])
@pytest.mark.parametrize("d", [1, 2, 3, 8, 16])
@torch.inference_mode()
def test_gather_replay(kernel, gb10, same, cap, w, d):
    p = kernel.bounded.Prefix("cuda", cap, striped=True)
    q = torch.randn(d, 1, 16, 256, device=p.keys.device, dtype=torch.bfloat16)
    k = torch.randn_like(p.keys)
    p.values.normal_()
    mask = torch.rand((d, cap), device=k.device) < 0.2
    pos = torch.arange(d, device=k.device)
    mask[:, 0] = True
    kernel.watch._write(p.keys, k)
    kernel.watch.mark(k, p.values, p.unsafe, None, cap)

    def run():
        return kernel.suffix.attend(
            q, p.keys, p.values, pos, mask, p.unsafe, striped=True
        )

    side = torch.cuda.Stream(device=k.device)
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        assert run() is not None
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    events = []
    with kernel.suffix.observe(gathered=events), torch.cuda.graph(g, stream=side):
        output = run()
    assert events and sum(n for _, n, _ in events) == d
    assert all((x, a) == (cap, w) for x, _, a in events)
    for n in (cap, 257, 4096, cap - 1):
        pos.copy_(torch.arange(n - d, n, device=k.device))
        q.normal_()
        q[0, 0, 0, 1] = float("inf") if n == 257 else 0.0
        mask[:, 1:].random_(0, 2)
        with kernel.suffix.observe(previous=True, gathered=[]) as calls:
            expected = run()
        assert calls == [(cap, d)]
        g.replay()
        same(output, expected)
